#!/usr/bin/env python3
"""Decide between two configurations with an alternating A/B test.

Sweeping is not enough: desktop GPU throughput drifts by up to 10% between
batches, so two numbers taken minutes apart prove nothing. This runs A and B
alternately (A B A B ...) and compares them pairwise, which cancels drift.

Verdict rules (match the skill's noise discipline):
  * every pair in the same direction + mean delta >= 3%  -> WINNER
  * every pair same direction but < 3%                   -> TIE (pick the cheaper)
  * directions disagree                                  -> TIE / NOISE

Usage
-----
  python ab_test.py --exe llama --model m.gguf \
      --base "-fa on -ngl 999 -c 32768 -np 1" \
      --a "-ub 512" --b "-ub 768" --rounds 2 --label ub

--exe defaults to llama (llama.exe on Windows); a missing binary is installed
automatically by serve_bench.measure().
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_bench import measure  # noqa: E402
from llama_env import default_exe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=default_exe("cli"),
                    help="llama / llama-server (with .exe on Windows)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj")
    ap.add_argument("--base", default="")
    ap.add_argument("--a", required=True, help="extra args for variant A")
    ap.add_argument("--b", required=True, help="extra args for variant B")
    ap.add_argument("--rounds", type=int, default=2, help="pairs (each pair = A then B)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--label", default="ab")
    a = ap.parse_args()

    print("base: %s" % a.base)
    print("A: %s\nB: %s\n" % (a.a.strip(), a.b.strip()))

    pairs = []
    for i in range(a.rounds):
        ra = measure(a.exe, a.model, a.base, a.a, a.port, 2, a.mmproj,
                     "%s_A%d" % (a.label, i + 1))
        rb = measure(a.exe, a.model, a.base, a.b, a.port, 2, a.mmproj,
                     "%s_B%d" % (a.label, i + 1))
        if "error" in ra or "error" in rb:
            print("round %d failed: %s %s" % (i + 1, ra.get("error"), rb.get("error")))
            continue
        pairs.append((ra["tg_avg"], rb["tg_avg"]))

    if not pairs:
        sys.exit("no usable rounds")

    print("\n| pair | A t/s | B t/s | delta |")
    print("|---:|---:|---:|---:|")
    wins_a = wins_b = 0
    for i, (va, vb) in enumerate(pairs, 1):
        d = 100 * (vb - va) / va
        if vb > va:
            wins_b += 1
        else:
            wins_a += 1
        print("| %d | %.2f | %.2f | %+.1f%% |" % (i, va, vb, d))

    ma = sum(p[0] for p in pairs) / len(pairs)
    mb = sum(p[1] for p in pairs) / len(pairs)
    mean_delta = 100 * (mb - ma) / ma
    print("\nmean: A %.2f | B %.2f | %+.1f%%" % (ma, mb, mean_delta))

    if wins_a == len(pairs) or wins_b == len(pairs):
        if abs(mean_delta) >= 3.0:
            winner = "B" if wins_b == len(pairs) else "A"
            wins = wins_b if winner == "B" else wins_a
            # mean_delta is signed from A's point of view; report the winner's
            # advantage as a positive margin so the verdict reads unambiguously.
            print("verdict: %s wins (%d/%d pairs, +%.1f%% margin)"
                  % (winner, wins, len(pairs), abs(mean_delta)))
        else:
            print("verdict: TIE - consistent but below 3%, pick the cheaper option")
    else:
        print("verdict: TIE / NOISE - direction flipped between pairs; do not act on it")


if __name__ == "__main__":
    main()
