#!/usr/bin/env python3
"""Server-level multi-stage verification driver (bench cannot test these axes).

Reads a stage list, starts ONE fresh llama-server per stage through the skill's
serve_bench.measure(), appends JSONL as it goes, and prints a compact line per
stage. Only one GPU instance may run at a time: a second one silently evicts
the first one's VRAM to shared memory and invalidates every number.

Paths come from --config so the same driver works on any machine / model.

Usage
-----
  python scripts/server_stages.py --config config.json \
      --stages server-stages.json --out server-results.jsonl \
      --logdir server-logs/ [--only tb,spec] [--port 8099]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_bench import measure, with_ctx  # noqa: E402

DEFAULTS = {
    "port": 8099,
    "n_predict": 96,
    "rounds": 1,
    "start_timeout": 180,
    "seed": 42,
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def preflight(cfg, port):
    """Print a warning (not a hard failure) if the GPU looks busy."""
    import subprocess
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout
        used = float(out.strip().splitlines()[0])
        if used > 4000:
            print("warning: %.0f MiB VRAM already in use; close heavy GPU apps "
                  "or stop the resident llama-server before measuring" % used,
                  file=sys.stderr)
        else:
            print("preflight: %.0f MiB VRAM in use (desktop only)" % used)
    except Exception:
        print("preflight: nvidia-smi unavailable; relying on measure() checks")
    print("preflight: port %d ; config model = %s"
          % (port, cfg.get("model", "?")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="shared config.json")
    ap.add_argument("--stages", required=True, help="stage list JSON")
    ap.add_argument("--out", default="server-results.jsonl")
    ap.add_argument("--logdir", default="server-logs")
    ap.add_argument("--only", default="", help="comma-separated label filters")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--ctx-probe", default="",
                    help="ctx-probe.json; use its best_ctx/max_ctx for every stage")
    ap.add_argument("--force-ctx", type=int, default=0,
                    help="override -c for every stage (wins over --ctx-probe)")
    a = ap.parse_args()

    cfg = dict(DEFAULTS)
    cfg.update(load_json(a.config))
    port = a.port if a.port is not None else cfg["port"]
    stages = load_json(a.stages)
    if isinstance(stages, dict):
        stages = stages.get("stages", [])
    filters = [s.strip() for s in a.only.split(",") if s.strip()]
    if filters:
        stages = [s for s in stages
                  if any(k in s.get("label", "") for k in filters)]

    ctx_override = 0
    if a.ctx_probe:
        probe = load_json(a.ctx_probe) or {}
        ctx_override = int(probe.get("best_ctx") or probe.get("max_ctx") or 0)
    if a.force_ctx:
        ctx_override = a.force_ctx

    os.makedirs(a.logdir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    preflight(cfg, port)

    t0 = time.time()
    print("stages: %d  port: %d  out: %s" % (len(stages), port, a.out), flush=True)
    if ctx_override:
        print("context override: -c %d (all stages)" % ctx_override, flush=True)
    with open(a.out, "a", encoding="utf-8") as out:
        for i, st in enumerate(stages, 1):
            label = st.get("label", "stage-%02d" % i)
            base = st.get("base", cfg.get("base", ""))
            if ctx_override:
                base = with_ctx(base, ctx_override)
            extra = st.get("extra", "")
            print("[%02d/%02d] %-38s %s" % (i, len(stages), label, extra),
                  flush=True)
            ts = time.time()
            rec = measure(
                cfg["exe_server"], cfg["model"],
                base=base, extra=extra, port=port,
                rounds=st.get("rounds", cfg["rounds"]),
                mmproj=cfg.get("mmproj"),
                label=label, logdir=a.logdir,
                n_predict=st.get("n_predict", cfg["n_predict"]),
                start_timeout=st.get("start_timeout", cfg["start_timeout"]),
                seed=cfg["seed"], verbose=False)
            rec.update({"group": st.get("group", "misc"), "extra": extra,
                        "base": base,
                        "elapsed_sec": round(time.time() - ts, 1)})
            if ctx_override:
                rec["ctx_override"] = ctx_override
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            if "error" in rec:
                print("    ERROR: %s (%.1fs)"
                      % (str(rec["error"])[:160], rec["elapsed_sec"]), flush=True)
            else:
                print("    tg %.2f  pp %.1f  vram %s MiB  accept %s  (%.1fs)"
                      % (rec["tg_avg"], rec["pp"], rec.get("vram_mib"),
                         rec.get("accept"), rec["elapsed_sec"]), flush=True)
    print("done in %.1f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
