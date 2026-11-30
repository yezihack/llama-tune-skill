#!/usr/bin/env python3
"""Purge illegal flags from an iterative-tune final_base and build a re-run plan.

Why this exists: coordinate descent only guarantees "best per axis", not a legal
combination. Two independent sweeps can produce `-b 1024 -ub 2048` (the server
silently clamps it to min(b, ub)), and a drift artefact can adopt `-mg 1` on a
single-GPU box, which then poisons every later stage with
`invalid value for main_gpu: 1 (available devices: 1)`.

check_legality() is also imported by build_report_spec.py, so the report and the
re-run plan use the SAME rules.

Usage
-----
  python scripts/make_supplement.py --summary results/summary.json \
      --config config.json --fix "-mg=0" \
      --rerun "repack,nopo,sm,b,ub" --out plan-supplement.json \
      [--moe-model <moe.gguf> --moe-out plan-moe.json]
"""
import argparse
import json
import os
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llama_env import default_exe  # noqa: E402

# (flag, value) pairs to force back into the base before generating a plan.
# Axis values used when --rerun is a plain comma-separated list.
AXIS_DEFAULTS = {
    "repack": [0, 1],
    "nopo": [0, 1],
    "ncmoe": [0, 4, 8, 12, 16],
    "sm": ["none", "layer"],
    "fa": ["off", "on"],
    "b": [1024, 2048, 4096],
    "ub": [512, 768, 1024, 2048],
    "t": [4, 6, 8, 10, 14],
    "poll": [0, 50, 100],
    "ctk": ["f16", "q8_0", "q4_0"],
    "ctv": ["f16", "q8_0", "q4_0"],
    "load": ["auto", "none", "mmap", "mlock"],
    "ngl": [0, 20, 28, 32, 99],
    "d": [0, 4096, 8192, 16384, 32768],
}
PP_AXES = {"b", "ub", "d", "fa"}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def flag_value(tokens, flag, default=None):
    for i, tok in enumerate(tokens[:-1]):
        if tok == flag:
            return tokens[i + 1]
    return default


def force_flag(base, flag, value):
    """Replace/append `flag value`; used to purge a bogus `-mg 1`."""
    toks = shlex.split(base or "")
    out, i, found = [], 0, False
    while i < len(toks):
        if toks[i] == flag and i + 1 < len(toks):
            out += [flag, str(value)]
            i += 2
            found = True
        else:
            out.append(toks[i])
            i += 1
    if not found:
        out += [flag, str(value)]
    return shlex.join(out)


def check_legality(base, n_gpu=1, dense=True):
    """Return (errors, warnings) for a launch/base string.

    errors   -> will break the run or silently change its meaning; must fix.
    warnings -> worth reviewing, but not necessarily wrong.
    """
    toks = shlex.split(base or "")
    errors, warnings = [], []
    b, ub = flag_value(toks, "-b"), flag_value(toks, "-ub")
    try:
        if b and ub and int(ub) > int(b):
            errors.append("-ub %s > -b %s: server clamps to min(b, ub), "
                          "bench does not error" % (ub, b))
    except ValueError:
        pass
    mg = flag_value(toks, "-mg")
    if n_gpu == 1 and mg is not None and str(mg) != "0":
        errors.append("-mg %s on a single GPU: later -sm stages fail with "
                      "'invalid value for main_gpu'" % mg)
    if dense and "-ncmoe" in toks:
        errors.append("-ncmoe on a dense model: MoE-only, no effect")
    if dense and "-ot" in toks:
        warnings.append("-ot present on a dense model: usually MoE-only")
    if "-ts" in toks and n_gpu == 1:
        warnings.append("-ts present on a single GPU: no second device to split")
    np_slots, ctx = flag_value(toks, "-np"), flag_value(toks, "-c")
    try:
        if np_slots and ctx and int(np_slots) * int(ctx) > 131072:
            warnings.append("-np %s x -c %s may exceed the KV budget"
                            % (np_slots, ctx))
    except ValueError:
        pass
    return errors, warnings


def parse_fix(items):
    out = []
    for item in items:
        if "=" not in item:
            raise SystemExit("--fix expects FLAG=VALUE, got %r" % item)
        flag, value = item.split("=", 1)
        out.append((flag.strip(), value.strip()))
    return out


def build_stages(rerun, stage_set):
    if rerun.strip().startswith("["):
        return json.loads(rerun)
    stages = []
    for axis in [x.strip() for x in rerun.split(",") if x.strip()]:
        if axis not in AXIS_DEFAULTS:
            raise SystemExit("no default values for axis %r; pass a JSON list "
                             "to --rerun instead" % axis)
        st = {"axis": axis, "values": AXIS_DEFAULTS[axis],
              "pick": "pp" if axis in PP_AXES else "tg",
              "skip_if_noise": False}
        if axis in ("b", "ub", "d"):
            st.update({"p": 4096, "n": 0, "r": 2})
        if stage_set:
            st["set"] = stage_set
        stages.append(st)
    return stages


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summary", required=True, help="results/summary.json")
    ap.add_argument("--config", help="shared config.json for exe/model paths")
    ap.add_argument("--fix", action="append", default=[],
                    help='force FLAG=VALUE, repeatable (e.g. --fix "-mg=0")')
    ap.add_argument("--rerun", default="",
                    help="comma-separated axis names, or a JSON stage list")
    ap.add_argument("--stage-set", default="",
                    help='JSON object of flags pinned inside each stage')
    ap.add_argument("--out", default="plan-supplement.json")
    ap.add_argument("--moe-model", help="optional MoE gguf for an -ncmoe plan")
    ap.add_argument("--moe-out", default="plan-moe.json")
    ap.add_argument("--moe-base", default="")
    ap.add_argument("--n-gpu", type=int, default=1)
    a = ap.parse_args()

    summary = load_json(a.summary)
    raw_base = summary.get("final_base", "")
    cfg = load_json(a.config) if a.config else {}

    errors, warnings = check_legality(raw_base, n_gpu=a.n_gpu)
    print("raw   base:", raw_base)
    for e in errors:
        print("  ERROR  :", e)
    for w in warnings:
        print("  WARN   :", w)

    base = raw_base
    for flag, value in parse_fix(a.fix):
        base = force_flag(base, flag, value)
    errors2, warnings2 = check_legality(base, n_gpu=a.n_gpu)
    print("clean base:", base)
    if errors2:
        print("  STILL ILLEGAL:", "; ".join(errors2))
    else:
        print("  legality gate: PASS")

    stage_set = json.loads(a.stage_set) if a.stage_set else {}
    plan = {
        "exe": cfg.get("exe_bench") or default_exe("bench"),
        "model": cfg.get("model", ""),
        "base": base,
        "p": 1024, "n": 96, "r": 2, "passes": 1,
        "stages": build_stages(a.rerun, stage_set),
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)
    print("wrote", a.out, "(%d stages)" % len(plan["stages"]))

    if a.moe_model:
        moe = {
            "exe": cfg.get("exe_bench") or default_exe("bench"),
            "model": a.moe_model,
            "base": a.moe_base or "-ngl 99 -fa on -b 1024 -ub 512 -t 8",
            "p": 512, "n": 64, "r": 1, "passes": 1,
            "stages": [{"axis": "ncmoe", "values": [0, 4, 8, 12, 16],
                        "pick": "tg", "skip_if_noise": False}],
        }
        with open(a.moe_out, "w", encoding="utf-8") as f:
            json.dump(moe, f, ensure_ascii=False, indent=2)
        print("wrote", a.moe_out)


if __name__ == "__main__":
    main()
