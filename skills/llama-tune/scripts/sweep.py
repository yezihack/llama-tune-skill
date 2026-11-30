#!/usr/bin/env python3
"""Sweep llama.cpp `llama bench` axes and rank the results.

llama bench accepts comma-separated values per flag and runs the cartesian
product in ONE process (the model is usually loaded only once), so one
invocation covers a full axis sweep cheaply. This script adds what bench does
not do:

* parse the structured `-o jsonl` output (falls back to the markdown table),
* split pp (prefill) and tg (decode) rows before ranking -- mixing a 3000 t/s
  pp row with a 30 t/s tg row into one ranking is a classic false conclusion,
* compute the marginal effect of each axis value, per metric,
* emit NOISE / WEAK / REAL verdicts using the skill's 3% / 5% discipline,
* expose `run_sweep()` for iterative_tune.py to chain axes.

Only compare runs INSIDE one invocation. Desktop GPU drift between separate
processes can reach 10%, larger than most real differences; use ab_test.py or
iterative_tune.py's `global` stages (which alternate) for those.

Usage
-----
  # prompt-processing sweep (prefill); --exe defaults to llama (llama.exe on
  # Windows). llama-bench / llama-bench.exe also work; a missing binary is
  # installed automatically via llama_env.
  python sweep.py --exe llama --model m.gguf \
      --base "-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 4096" \
      --axes "ub=256,512,768,1024" --p 4096 --n 0 --r 3

  # generation sweep; pp and tg are reported separately
  python sweep.py ... --axes "ctk=f16,q8_0;ctv=f16,q8_0" --p 512 --n 128

  # two axes at once (interaction check, NOT for fixing both values)
  python sweep.py ... --axes "ub=512,768;b=2048,4096" --p 4096 --n 0

  # MoE expert split / tensor override
  python sweep.py ... --axes "ncmoe=8,10,12,14,16" --p 512 --n 128
  python sweep.py ... --axes "ot=.exps.=CPU" --p 512 --n 128
"""
import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llama_env import default_exe, ensure_llama  # noqa: E402

# axis key -> bench CLI flag. Covers the full llama.cpp performance surface.
FLAG = {
    # --- batch / context ---
    "ub": "-ub", "b": "-b", "p": "-p", "n": "-n", "d": "-d",
    # --- KV cache / attention ---
    "ctk": "-ctk", "ctv": "-ctv", "fa": "-fa", "nkvo": "-nkvo",
    # --- CPU threads / affinity ---
    "t": "-t", "tb": "-tb", "C": "-C", "Cr": "-Cr",
    "cpu_strict": "--cpu-strict", "poll": "--poll",
    "numa": "--numa", "prio": "--prio",
    # --- GPU offload / multi-GPU ---
    "ngl": "-ngl", "sm": "-sm", "mg": "-mg", "ts": "-ts", "dev": "-dev",
    # --- MoE ---
    "ncmoe": "-ncmoe", "ot": "-ot",
    # --- model loading / memory mapping ---
    "load": "-lm", "lzm": "-lzm", "no_mmap": "--no-mmap",
    "mlock": "--mlock", "mmap_threshold": "--mmap-threshold",
    # --- kernels / misc switches ---
    "mul_mat_q": "--mul-mat-q", "repack": "--repack", "nopo": "-nopo",
    "no_host": "--no-host", "embd": "-embd", "no_warmup": "--no-warmup",
    # --- auto-fit ---
    "fit": "--fit", "fitt": "-fitt", "fitc": "-fitc",
    # --- server-only (listed for completeness; bench will reject them) ---
    "np": "-np", "c": "-c", "spec_type": "--spec-type",
    "spec_n_max": "--spec-draft-n-max",
}

# These are bench *process* options, not per-test parameters: they cannot be
# comma-swept in one invocation. Compare them with alternating invocations
# (see iterative_tune.py `global` stages) or at server level.
GLOBAL_BENCH = {"numa", "prio", "no_warmup", "fitt", "fitc", "fit",
                "delay", "mmap_threshold", "mul_mat_q", "no_mmap", "mlock"}

# axis key -> field name in bench's jsonl record
FIELD = {
    "ub": "n_ubatch", "b": "n_batch", "ctk": "type_k", "ctv": "type_v",
    "fa": "flash_attn", "t": "n_threads", "C": "cpu_mask",
    "cpu_strict": "cpu_strict", "poll": "poll", "ngl": "n_gpu_layers",
    "ncmoe": "n_cpu_moe", "sm": "split_mode", "mg": "main_gpu",
    "ts": "tensor_split", "dev": "devices", "nkvo": "no_kv_offload",
    "load": "load_mode", "lzm": "lazy_mode", "embd": "embeddings",
    "repack": "repack", "nopo": "no_op_offload", "no_host": "no_host",
    "ot": "tensor_buft_overrides", "fitt": "fit_target",
    "fitc": "fit_min_ctx", "d": "n_depth", "p": "n_prompt", "n": "n_gen",
}

BOOL_AXES = {"cpu_strict", "repack", "no_host", "embd", "nkvo", "nopo",
             "no_warmup", "fit"}


def canon(key, val):
    """Normalise a requested / reported axis value to a comparable string."""
    s = str(val).strip().lower()
    if s in ("true", "false"):
        s = "1" if s == "true" else "0"
    if key == "fa":
        return {"1": "on", "0": "off", "on": "on", "off": "off"}.get(s, s)
    if key in BOOL_AXES:
        return {"1": "1", "0": "0", "on": "1", "off": "0"}.get(s, s)
    return s


def parse_axes(spec):
    axes = []
    for part in spec.split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            sys.exit("bad axis %r, expected key=v1,v2" % part)
        key, vals = part.split("=", 1)
        key = key.strip()
        if key not in FLAG:
            sys.exit("unknown axis %r; known: %s" % (key, ", ".join(sorted(FLAG))))
        axes.append((key, [v.strip() for v in vals.split(",") if v.strip()]))
    if not axes:
        sys.exit("no axes given")
    return axes


def parse_jsonl(text):
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{") or "avg_ts" not in line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        np_, ng = d.get("n_prompt", 0), d.get("n_gen", 0)
        metric = "tg" if ng and not np_ else ("pp" if np_ and not ng else "other")
        rows.append({"metric": metric, "ts": float(d.get("avg_ts") or 0),
                     "stddev": float(d.get("stddev_ts") or 0),
                     "depth": d.get("n_depth", 0), "raw": d})
    return rows


def parse_md(text):
    """Legacy fallback when a build does not support -o jsonl."""
    header, rows = None, []
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if header is None:
            header = cells
            continue
        if set("".join(cells)) <= set("-: "):
            continue
        if len(cells) == len(header):
            rows.append(cells)
    if not header:
        return []
    tps_i = next((i for i, h in enumerate(header) if h.startswith("t/s")), len(header) - 1)
    test_i = next((i for i, h in enumerate(header) if h == "test"), None)
    out = []
    for cells in rows:
        m = re.search(r"-?\d+(?:\.\d+)?", cells[tps_i].replace(",", ""))
        if not m:
            continue
        test = cells[test_i] if test_i is not None else ""
        metric = "tg" if test.startswith("tg") else ("pp" if test.startswith("pp") else "other")
        out.append({"metric": metric, "ts": float(m.group()), "stddev": 0,
                    "depth": 0, "raw": {}})
    return out


def _axis_value(row, key, values):
    """Map a bench record back to the requested axis value."""
    field = FIELD.get(key)
    raw = row["raw"]
    if field and field in raw:
        got = canon(key, raw[field])
        for v in values:
            if canon(key, v) == got:
                return v
    return None


def strip_flags(base, flags):
    """Remove `flag value` pairs that will be re-supplied as sweep axes.

    llama-bench accepts repeated flags, but a stale value in `--base` combined
    with a comma-swept value produces ambiguous configs (and sometimes no rows
    at all). Always start a stage from a base free of the swept flag.
    """
    toks = shlex.split(base or "")
    out, i = [], 0
    while i < len(toks):
        if toks[i] in flags and i + 1 < len(toks):
            i += 2
        else:
            out.append(toks[i])
            i += 1
    return out


def build_cmd(exe, model, base, axes, p, n, r):
    cmd = [exe]
    if "bench" not in os.path.basename(exe).lower():
        cmd.append("bench")
    cmd += ["-m", model] + strip_flags(base, {FLAG[k] for k, _ in axes})
    for key, vals in axes:
        cmd += [FLAG[key], ",".join(str(v) for v in vals)]
    cmd += ["-p", str(p), "-n", str(n), "-r", str(r), "-o", "jsonl"]
    return cmd


def analyse(rows, key, values):
    """Return per-metric marginals, spread, verdict and best value."""
    result = {}
    for metric in ("pp", "tg", "other"):
        sub = [r for r in rows if r["metric"] == metric]
        if not sub:
            continue
        groups = {}
        for r in sub:
            v = _axis_value(r, key, values)
            if v is not None:
                groups.setdefault(v, []).append(r["ts"])
        if not groups:
            # jsonl field mapping failed: fall back to first-seen order
            distinct = []
            for r in sub:
                sig = str(r["raw"].get(FIELD.get(key, ""), ""))
                if sig not in distinct:
                    distinct.append(sig)
            if len(distinct) == len(values):
                mapping = dict(zip(distinct, values))
                for r in sub:
                    sig = str(r["raw"].get(FIELD.get(key, ""), ""))
                    groups.setdefault(mapping[sig], []).append(r["ts"])
        if not groups:
            continue
        means = {v: sum(x) / len(x) for v, x in groups.items()}
        hi, lo = max(means.values()), min(means.values())
        spread = 100 * (hi - lo) / hi if hi else 0
        verdict = "REAL" if spread >= 5 else ("WEAK" if spread >= 3 else "NOISE")
        best = max(means, key=means.get)
        result[metric] = {
            "rows": [{"value": _axis_value(r, key, values), "ts": round(r["ts"], 2),
                      "depth": r["depth"]} for r in sub],
            "means": {k: round(v, 2) for k, v in means.items()},
            "spread_pct": round(spread, 2), "verdict": verdict, "best": best,
        }
    return result


def run_sweep(exe, model, base, key, values, p=1024, n=96, r=2,
              pick="tg", current=None, min_gain=3.0, verbose=True):
    """One axis, one bench invocation. Return a stage record with a decision."""
    exe = ensure_llama(exe, role="bench", verbose=verbose)
    rec = {"axis": key, "values": values, "p": p, "n": n, "r": r,
           "pick": pick, "current": current, "base": base, "exe": exe}
    if key in GLOBAL_BENCH:
        rec["error"] = ("axis %r is a bench process option; use a `global` "
                        "stage in iterative_tune.py (alternating invocations)" % key)
        return rec
    cmd = build_cmd(exe, model, base, [(key, values)], p, n, r)
    if verbose:
        print("$ " + " ".join(cmd), file=sys.stderr, flush=True)
    out = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    rows = parse_jsonl(out.stdout)
    if not rows:
        rows = parse_md(out.stdout)
    if not rows:
        rec["error"] = "bench failed or produced no parsable rows"
        rec["stderr"] = out.stderr[-1200:]
        rec["stdout"] = out.stdout[-1200:]
        return rec
    metrics = analyse(rows, key, values)
    rec["metrics"] = metrics

    # --- decide: use the chosen metric, but require both a real spread and
    #     a >= min_gain improvement over the current value. This is what keeps
    #     an iterative coordinate search from chasing 1% noise. ---
    m = metrics.get(pick)
    if not m:
        m = metrics.get("tg") or metrics.get("pp")
    if m:
        best = m["best"]
        cur = current if current is not None else values[0]
        means = m["means"]
        gain = (100 * (means[best] - means[cur]) / means[cur]) if cur in means else None
        if m["verdict"] == "NOISE":
            chosen, why = cur, "NOISE (spread %.1f%%) - keep current" % m["spread_pct"]
        elif gain is not None and gain < min_gain:
            chosen, why = cur, "gain %.1f%% < %.1f%% - keep current" % (gain, min_gain)
        else:
            chosen, why = best, "adopt %s (%+.1f%%, %s)" % (
                best, gain if gain is not None else 0, m["verdict"])
        rec.update({"best": best, "chosen": chosen, "why": why,
                    "gain_pct": round(gain, 2) if gain is not None else None})
        if verbose:
            for mm, d in metrics.items():
                print("  [%s] %s  spread %.1f%%  best=%s  %s"
                      % (mm, d["means"], d["spread_pct"], d["best"], d["verdict"]),
                      file=sys.stderr, flush=True)
            print("  -> %s" % why, file=sys.stderr, flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=default_exe("cli"),
                    help="llama / llama-bench (with .exe on Windows); "
                         "auto-installed if missing")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", default="", help="fixed args shared by all runs")
    ap.add_argument("--axes", required=True, help='e.g. "ub=512,768;b=2048,4096"')
    ap.add_argument("--p", type=int, default=4096)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--r", type=int, default=3)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    exe = ensure_llama(a.exe, role="bench")

    axes = parse_axes(a.axes)
    if len(axes) == 1:
        rec = run_sweep(exe, a.model, a.base, axes[0][0], axes[0][1],
                        a.p, a.n, a.r)
        if a.json:
            print(json.dumps(rec, ensure_ascii=False, indent=2))
            return
        if "error" in rec:
            sys.exit(rec["error"])
        for metric, d in rec["metrics"].items():
            print("\n## %s (same batch only)" % metric)
            print("| value | mean t/s | % of best |")
            print("|---|---:|---:|")
            hi = max(d["means"].values())
            for v, m in sorted(d["means"].items(), key=lambda kv: -kv[1]):
                print("| %s | %.2f | %.1f%% |" % (v, m, 100 * m / hi))
            print("spread %.1f%% -> %s" % (d["spread_pct"], d["verdict"]))
        print("\n**best:** %s -> %s" % (rec.get("best"), rec.get("why")))
        return

    # multiple axes: pure interaction view, no per-axis decision
    cmd = build_cmd(exe, a.model, a.base, axes, a.p, a.n, a.r)
    print("$ " + " ".join(cmd), file=sys.stderr)
    out = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    rows = parse_jsonl(out.stdout) or parse_md(out.stdout)
    if not rows:
        sys.exit("bench failed: " + out.stderr[-1000:])
    by_metric = {}
    for row in rows:
        by_metric.setdefault(row["metric"], []).append(row)
    for metric, sub in by_metric.items():
        sub.sort(key=lambda r: -r["ts"])
        print("\n## ranked %s (same batch only)\n" % metric)
        print("| t/s | config |")
        print("|---:|---|")
        for r in sub[:20]:
            cfg = ", ".join("%s=%s" % (k, r["raw"].get(FIELD.get(k, ""), "?"))
                            for k, _ in axes)
            print("| %.2f | %s |" % (r["ts"], cfg))


if __name__ == "__main__":
    main()
