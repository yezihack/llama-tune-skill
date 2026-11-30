#!/usr/bin/env python3
"""Resolve a close call between the top-2 candidates with alternating A/B.

Reads server-results.jsonl, drops control / prompt-repetition candidates, and
only runs the A/B when the gap is in the "needs a decision" band (default 3-8%).
Every run APPENDS a batch to ab-runs.json, so two or more independent batches
can be combined honestly instead of overwriting the first one.

Why the append matters: a 4.1% gap can reproduce as -3.4% in one batch and
-2.3% in the next. Both point the same way, but the strict verdict is TIE, not
"a decisive win". Report the direction count and the TIE, never just one batch.

Usage
-----
  python scripts/run_ab.py --config config.json \
      --server-results server-results.jsonl --group spec \
      --out ab-result.txt --runs-json ab-runs.json [--reset]
"""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AB_TEST = os.path.join(HERE, "ab_test.py")

PAIR_RE = re.compile(r"^\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|")
MEAN_RE = re.compile(r"mean:\s*A\s*([\d.]+)\s*\|\s*B\s*([\d.]+)\s*\|\s*([+-][\d.]+)%")
VERDICT_RE = re.compile(r"^verdict:\s*(.+)$", re.M)


def load_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def pick_candidates(rows, group, excludes):
    def excluded(r):
        text = r.get("extra", "") + " " + r.get("label", "")
        return any(k.strip() and k.strip() in text for k in excludes)
    cands = [r for r in rows
             if r.get("group") == group and r.get("tg_avg")
             and "error" not in r and not excluded(r)]
    cands.sort(key=lambda x: x["tg_avg"], reverse=True)
    return cands


def parse_ab_output(text):
    pairs = []
    for line in text.splitlines():
        m = PAIR_RE.match(line.strip())
        if m:
            pairs.append([float(m.group(2)), float(m.group(3))])
    mm = MEAN_RE.search(text)
    vm = VERDICT_RE.findall(text)
    if not pairs or not mm:
        return None
    return {
        "pairs": pairs,
        "mean_a": float(mm.group(1)),
        "mean_b": float(mm.group(2)),
        "delta_pct": float(mm.group(3)),
        "strict_verdict": vm[-1].strip() if vm else "unknown",
    }


def combined(runs, low):
    pairs = [p for r in runs for p in r["pairs"]]
    a_wins = sum(1 for va, vb in pairs if va > vb)
    margins = [abs(r["delta_pct"]) for r in runs]
    all_clear = bool(margins) and min(margins) >= low
    if not pairs:
        conclusion = "No usable A/B pairs."
    elif a_wins == len(pairs) and all_clear:
        conclusion = ("A leads in %d/%d pairs and every batch clears the %.0f%% "
                      "threshold: A is the winner." % (a_wins, len(pairs), low))
    elif a_wins == len(pairs):
        conclusion = (
            "A leads the direction in %d/%d pairs, but at least one batch is "
            "below the %.0f%% threshold (min margin %.1f%%), so the strict "
            "verdict is TIE. Keep A only if it is also the cheaper / lower-VRAM "
            "option; do not report the margin as a decisive win."
            % (a_wins, len(pairs), low, min(margins)))
    else:
        conclusion = ("Direction is inconsistent (%d/%d pairs for A): NOISE, "
                      "do not change the config." % (a_wins, len(pairs)))
    return {"pairs_a_wins": a_wins, "pairs_total": len(pairs),
            "min_margin_pct": min(margins) if margins else 0,
            "strict_verdict": "A wins" if all_clear and a_wins == len(pairs)
                              else "TIE" if a_wins == len(pairs) else "NOISE",
            "conclusion": conclusion}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--server-results", default="server-results.jsonl")
    ap.add_argument("--group", default="spec")
    ap.add_argument("--exclude", default="ngram-cache,spec-type none",
                    help="comma-separated substrings to drop from candidates")
    ap.add_argument("--low", type=float, default=3.0)
    ap.add_argument("--high", type=float, default=8.0)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--out", default="ab-result.txt")
    ap.add_argument("--runs-json", default="ab-runs.json")
    ap.add_argument("--reset", action="store_true",
                    help="start a fresh ab-runs.json instead of appending")
    a = ap.parse_args()

    with open(a.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    rows = load_jsonl(a.server_results)
    excludes = a.exclude.split(",")
    cands = pick_candidates(rows, a.group, excludes)
    if len(cands) < 2:
        sys.exit("need at least two candidates in group %r (got %d)"
                 % (a.group, len(cands)))

    best, second = cands[0], cands[1]
    delta = 100 * (best["tg_avg"] - second["tg_avg"]) / second["tg_avg"]
    print("top1 %-20s %6.2f t/s  %s" % (best["label"], best["tg_avg"],
                                        best.get("extra", "")))
    print("top2 %-20s %6.2f t/s  %s" % (second["label"], second["tg_avg"],
                                        second.get("extra", "")))
    print("gap  %.1f%%  (band %.1f-%.1f%%)" % (delta, a.low, a.high))

    if delta >= a.high:
        print("verdict: CLEAR WIN (>=%.0f%%), no alternating A/B needed" % a.high)
        return
    if delta < a.low:
        print("verdict: NOISE (<%.0f%%), pick the cheaper / more stable option: %s"
              % (a.low, best["label"]))
        return

    port = a.port if a.port is not None else cfg.get("port", 8099)
    cmd = [cfg.get("python") or sys.executable, AB_TEST,
           "--exe", cfg["exe_server"], "--model", cfg["model"],
           "--base", cfg.get("base", ""),
           "--a", best.get("extra", ""), "--b", second.get("extra", ""),
           "--rounds", str(a.rounds), "--port", str(port),
           "--label", "ab-%s" % a.group]
    if cfg.get("mmproj"):
        cmd += ["--mmproj", cfg["mmproj"]]

    print("running alternating A/B ...", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            errors="replace")
    lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    proc.wait()
    text = "".join(lines)
    with open(a.out, "a", encoding="utf-8") as f:
        f.write("\n=== batch ===\n")
        f.write("A: %s\nB: %s\ngap: %.1f%%\n\n"
                % (best.get("extra", ""), second.get("extra", ""), delta))
        f.write(text)
        f.write("\nexit=%d\n" % proc.returncode)

    result = parse_ab_output(text)
    if not result:
        sys.exit("A/B output had no pairs/mean; see %s" % a.out)

    data = {}
    if os.path.exists(a.runs_json) and not a.reset:
        try:
            with open(a.runs_json, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = {}
    runs = data.get("runs", [])
    result.update({
        "batch": "批次 %d" % (len(runs) + 1),
        "source": a.out,
        "a": best.get("extra", ""),
        "b": second.get("extra", ""),
        "scan_gap_pct": round(delta, 1),
    })
    runs.append(result)
    data.update({
        "purpose": "Resolve the top-2 close call with alternating A B / B A pairs.",
        "a": best.get("extra", ""),
        "b": second.get("extra", ""),
        "base": cfg.get("base", ""),
        "method_note": (
            "ab_test.py calls serve_bench.measure() with the default "
            "n_predict=300, whereas server_stages.py usually uses 96. Longer "
            "generations average lower t/s, so A/B absolute numbers are NOT "
            "comparable with the server spec table; only within-batch A vs B "
            "deltas are meaningful."),
        "runs": runs,
        "combined": combined(runs, a.low),
    })
    with open(a.runs_json, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print("combined: %d/%d pairs for A | %s"
          % (data["combined"]["pairs_a_wins"],
             data["combined"]["pairs_total"],
             data["combined"]["strict_verdict"]))
    print("wrote %s and %s" % (a.out, a.runs_json))


if __name__ == "__main__":
    main()
