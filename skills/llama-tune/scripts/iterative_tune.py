#!/usr/bin/env python3
"""Coordinate-descent tuner: sweep one axis, adopt the winner, sweep the next.

Unlike "measure a baseline then compare everything to it", this driver keeps
RE-COMBINING: every stage starts from the best config found so far. Running the
stage list twice (passes=2) catches the known interactions (e.g. -ub's optimum
moves with -b, -fa gates quantized V cache).

Two stage types
---------------
* `sweep`  : one llama-bench process, comma-separated values in one flag.
             Cheap (model loaded once), same-batch comparison, low drift.
* `global` : bench PROCESS options that cannot be comma-swept (--numa,
             --no-warmup, --prio, -fitt/-fitc, --fit). Each variant needs its
             own process, so runs are alternated A B / B A across rounds to
             cancel desktop-GPU drift. Do not compare two single runs.

Plan file (JSON)
----------------
{
  "exe":   "llama",
  "model": "/path/to/models/m.gguf",
  "base":  "-ngl 99 -fa on -b 2048 -ub 512 -t 6",
  "p": 1024, "n": 96, "r": 2,
  "passes": 2,
  "stages": [
    {"axis":"b",  "values":[512,1024,2048,4096,8192], "pick":"pp",
     "p":4096, "n":0, "r":2},
    {"axis":"ub", "values":[128,256,512,768,1024,2048], "pick":"pp",
     "p":4096, "n":0, "r":2},
    {"axis":"ctk","values":["f16","q8_0","q4_0"], "pick":"tg"},
    {"axis":"t",  "values":[4,6,8,10,14,20], "pick":"tg"},
    {"type":"global", "label":"no-warmup", "pick":"tg", "rounds":2,
     "variants":[{"name":"warmup","args":""},
                 {"name":"no-warmup","args":"--no-warmup"}]}
  ]
}
`exe` may also be an absolute path and may carry .exe on Windows; a missing
llama binary is installed automatically (see llama_env.py).

Usage
-----
  python iterative_tune.py --plan plan.json --out-dir results/
  python iterative_tune.py --plan plan.json --out-dir results/ --passes 1
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sweep import FLAG, parse_jsonl, run_sweep  # noqa: E402
from llama_env import ensure_llama  # noqa: E402


def set_flag(tokens, flag, value):
    """Replace (or append) `flag value` in a token list."""
    out, i, found = [], 0, False
    while i < len(tokens):
        if tokens[i] == flag and i + 1 < len(tokens):
            out += [flag, str(value)]
            i += 2
            found = True
        else:
            out.append(tokens[i])
            i += 1
    if not found:
        out += [flag, str(value)]
    return out


def get_flag(tokens, flag):
    for i, t in enumerate(tokens[:-1]):
        if t == flag:
            return tokens[i + 1]
    return None


def _bench(exe, model, tokens, p, n, r, extra_args=""):
    cmd = [exe, "-m", model] + list(tokens) + shlex.split(extra_args or "")
    cmd += ["-p", str(p), "-n", str(n), "-r", str(r), "-o", "jsonl"]
    out = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    rows = parse_jsonl(out.stdout)
    got = {}
    for metric in ("pp", "tg"):
        vals = [x["ts"] for x in rows if x["metric"] == metric]
        if vals:
            got[metric] = round(sum(vals) / len(vals), 2)
    return got, out


def run_probe(exe, model, tokens, stage, defaults):
    """Single-invocation capability probe: does this build/device accept the flag?"""
    args = stage.get("args", "")
    got, out = _bench(exe, model, tokens,
                      stage.get("p", defaults["p"]), stage.get("n", defaults["n"]),
                      stage.get("r", 1), args)
    text = (out.stdout + out.stderr)
    errs = [l.strip() for l in text.splitlines()
            if re.search(r"error|invalid|unknown|not support|unsupported", l, re.I)]
    return {"label": stage.get("label", args), "type": "probe", "args": args,
            "returncode": out.returncode, "rows": got,
            "ok": out.returncode == 0 and bool(got) and not errs,
            "errors": errs[:4]}


def run_global(exe, model, tokens, stage, defaults):
    """Alternating A B / B A across separate processes."""
    p = stage.get("p", defaults["p"])
    n = stage.get("n", defaults["n"])
    r = stage.get("r", 1)
    rounds = stage.get("rounds", 2)
    variants = stage["variants"]
    samples = {v["name"]: {"pp": [], "tg": []} for v in variants}
    trace = []
    for cycle in range(rounds):
        order = variants if cycle % 2 == 0 else list(reversed(variants))
        for v in order:
            got, out = _bench(exe, model, tokens, p, n, r, v.get("args", ""))
            for metric, val in got.items():
                samples[v["name"]][metric].append(val)
            trace.append({"cycle": cycle + 1, "variant": v["name"], **got})
            if not got:
                trace[-1]["error"] = out.stderr[-400:]
            print("    cycle %d %-22s %s" % (cycle + 1, v["name"], got), flush=True)

    pick = stage.get("pick", "tg")
    means = {name: (sum(s[pick]) / len(s[pick]) if s[pick] else 0)
             for name, s in samples.items()}
    valid = {k: v for k, v in means.items() if v}
    if not valid:
        return {"label": stage.get("label", "global"), "error": "no usable rows",
                "trace": trace}
    hi, lo = max(valid.values()), min(valid.values())
    spread = 100 * (hi - lo) / hi if hi else 0
    verdict = "REAL" if spread >= 5 else ("WEAK" if spread >= 3 else "NOISE")
    winner = max(valid, key=valid.get)

    # pairwise direction check across cycles (drift resistance)
    directions = []
    for cycle in range(rounds):
        by_name = {t["variant"]: t.get(pick) for t in trace if t["cycle"] == cycle + 1}
        if len(by_name) == len(variants) and all(by_name.values()):
            others = [k for k in by_name if k != winner]
            directions.append(all(by_name[winner] >= by_name[o] for o in others))
    consistent = bool(directions) and all(directions)
    adopted = verdict != "NOISE" and consistent and spread >= 3
    return {
        "label": stage.get("label", "global"), "type": "global", "pick": pick,
        "means": {k: round(v, 2) for k, v in means.items()},
        "spread_pct": round(spread, 2), "verdict": verdict,
        "winner": winner, "consistent": consistent, "adopted": adopted,
        "trace": trace,
        "adopt_args": (next(v["args"] for v in variants if v["name"] == winner)
                       if adopted and stage.get("adopt", True) else ""),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--passes", type=int, default=None)
    a = ap.parse_args()

    with open(a.plan, "r", encoding="utf-8") as f:
        plan = json.load(f)
    os.makedirs(a.out_dir, exist_ok=True)
    exe = ensure_llama(plan["exe"], role="bench")
    model = plan["model"]
    defaults = {"p": plan.get("p", 1024), "n": plan.get("n", 96),
                "r": plan.get("r", 2)}
    passes = a.passes if a.passes is not None else plan.get("passes", 2)
    tokens = shlex.split(plan.get("base", ""))
    stages = plan["stages"]

    logpath = os.path.join(a.out_dir, "stages.jsonl")
    log = open(logpath, "w", encoding="utf-8")
    t0 = time.time()
    first_pass_verdict = {}
    print("start: %s\nbase: %s\n" % (time.strftime("%F %T"), " ".join(tokens)), flush=True)

    for pass_no in range(1, passes + 1):
        print("===== PASS %d / %d =====" % (pass_no, passes), flush=True)
        for idx, st in enumerate(stages, 1):
            kind = st.get("type", "sweep")
            if pass_no > 1 and kind in ("global", "probe"):
                continue  # process-level flags and capability probes run once
            if (pass_no > 1 and kind == "sweep" and st.get("skip_if_noise", True)
                    and first_pass_verdict.get(st["axis"]) == "NOISE"):
                print("[%02d] pass%d %-6s skipped (pass1 NOISE)"
                      % (idx, pass_no, st["axis"]), flush=True)
                continue

            # temporary `set` guards invalid combinations (e.g. sweep -ub with
            # -b pinned high, or compare -fa off under f16 KV) without
            # persisting those values into the evolving config.
            stage_tokens = list(tokens)
            for flag, val in st.get("set", {}).items():
                stage_tokens = set_flag(stage_tokens, flag, val)

            if kind == "probe":
                print("[%02d] probe  %s" % (idx, st.get("label")), flush=True)
                rec = run_probe(exe, model, stage_tokens, st, defaults)
                print("    -> ok=%s %s %s"
                      % (rec["ok"], rec["rows"], rec["errors"][:1]), flush=True)
            elif kind == "global":
                print("[%02d] global %s" % (idx, st.get("label")), flush=True)
                rec = run_global(exe, model, stage_tokens, st, defaults)
                if rec.get("adopt_args"):
                    tokens += shlex.split(rec["adopt_args"])
                    print("    -> adopted: %s" % rec["adopt_args"], flush=True)
                else:
                    print("    -> no change (%s, consistent=%s)"
                          % (rec.get("verdict"), rec.get("consistent")), flush=True)
            else:
                key = st["axis"]
                flag = FLAG[key]
                values = [str(v) for v in st["values"]]
                current = get_flag(stage_tokens, flag)
                print("[%02d] pass%d %-6s %s  (current=%s)"
                      % (idx, pass_no, key, ",".join(values), current), flush=True)
                rec = run_sweep(exe, model, shlex.join(stage_tokens), key, values,
                                st.get("p", defaults["p"]),
                                st.get("n", defaults["n"]),
                                st.get("r", defaults["r"]),
                                st.get("pick", "tg"), current,
                                st.get("min_gain", 3.0), verbose=False)
                rec.update({"pass": pass_no, "stage": idx,
                            "stage_set": st.get("set", {})})
                if "error" in rec:
                    print("    ERROR: %s" % rec["error"], flush=True)
                else:
                    for metric, d in rec["metrics"].items():
                        print("    %-3s spread %5.1f%% %-5s means=%s"
                              % (metric, d["spread_pct"], d["verdict"], d["means"]),
                              flush=True)
                    chosen = rec["chosen"]
                    tokens = set_flag(tokens, flag, chosen)
                    verdict = rec["metrics"].get(rec["pick"], {}).get("verdict")
                    if pass_no == 1:
                        first_pass_verdict[key] = verdict
                    print("    -> %s | now %s" % (rec["why"], flag + " " + chosen),
                          flush=True)
                    rec["base_after"] = shlex.join(tokens)
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log.flush()

    summary = {
        "exe": exe, "model": model, "passes": passes,
        "final_base": shlex.join(tokens),
        "elapsed_sec": round(time.time() - t0, 1),
        "finished": time.strftime("%F %T"),
    }
    with open(os.path.join(a.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log.close()
    print("\nFINAL: %s\n%.1f s elapsed" % (summary["final_base"], summary["elapsed_sec"]),
          flush=True)


if __name__ == "__main__":
    main()
