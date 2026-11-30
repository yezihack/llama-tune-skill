#!/usr/bin/env python3
"""Measure one llama-server configuration with fixed seeds.

Why this exists: `llama bench` cannot exercise speculative decoding, prompt
caching, mmproj, or HTTP overhead. Anything that touches `--spec-*` must be
measured through a real server. This script starts the server, waits for
/health, throws away a warmup request (the first request pays cold-start
cost and will otherwise poison your numbers), then runs N rounds of
English TG, Chinese TG and long-prompt PP.

Usage
-----
  python serve_bench.py --exe llama --model m.gguf \
      --base "-fa on -ngl 999 --jinja -c 32768 -np 1 -t 6 -tb 6 \
              --cache-type-k q8_0 --cache-type-v q8_0" \
      --extra "--spec-type draft-mtp --spec-draft-n-max 2" \
      --label mtp-n2 --rounds 3

--exe defaults to llama (llama.exe on Windows); llama-server /
llama-server.exe also work. A missing binary is installed automatically.

Import it from ab_test.py via `measure(...)`.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llama_env import default_exe, ensure_llama  # noqa: E402

EN = ("Write a detailed technical explanation of how GPU memory bandwidth limits "
      "large language model inference speed. Include at least 400 words covering "
      "memory-bound decoding, arithmetic intensity, and quantization trade-offs.")
ZH = ("写一篇关于分布式系统一致性协议的技术长文，涵盖 Paxos、Raft 与两阶段提交的工程权衡。")


def _words(n, seed=42):
    import random
    rnd = random.Random(seed)
    vocab = ("quantization bandwidth inference kernel tensor memory throughput latency "
             "pipeline shard roofline arithmetic decode prefill token batch cache").split()
    return " ".join(rnd.choice(vocab) for _ in range(n))


PP = "Summarize the following technical notes and give a conclusion.\n\n" + _words(3000)


def _post(base, payload, timeout=1800):
    req = urllib.request.Request(base + "/completion",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def _wait(base, proc, limit):
    t0 = time.time()
    while time.time() - t0 < limit:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as r:
                if b"ok" in r.read():
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def _kill(proc):
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        try:
            os.killpg(os.getpgid(proc.pid), 15)
        except Exception:
            proc.terminate()
    try:
        proc.wait(timeout=15)
    except Exception:
        pass


def _vram_used():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


def _vram_sampler(stop, peak):
    while not stop.is_set():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            v = int(out.strip().splitlines()[0])
            peak[0] = max(peak[0], v)
        except Exception:
            return
        time.sleep(0.4)


def measure(exe, model, base="", extra="", port=8080, rounds=3,
            mmproj=None, label="run", logdir=".", n_predict=300,
            start_timeout=240, seed=42, verbose=True):
    """Start server with base+extra, measure, stop. Returns a result dict."""
    exe = ensure_llama(exe, role="server", verbose=verbose)
    base_url = "http://127.0.0.1:%d" % port
    cmd = [exe]
    # unified CLI (`llama[.exe] server`) vs standalone `llama-server[.exe]`
    if "server" not in os.path.basename(exe).lower():
        cmd.append("server")
    cmd += ["-m", model]
    if mmproj:
        cmd += ["--mmproj", mmproj]
    cmd += shlex.split(base) + shlex.split(extra)
    if "--host" not in cmd:
        cmd += ["--host", "127.0.0.1"]
    if "--port" not in cmd:
        cmd += ["--port", str(port)]

    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)[:60]
    logpath = os.path.join(logdir, safe + ".log")
    rec = {"label": label, "extra": extra.strip()}
    peak = [0]
    stop = threading.Event()

    # Preflight: a second instance on the same GPU can evict pages of the first
    # to shared memory (most visibly on Windows). Nothing errors, both just get
    # slow and the numbers become garbage.
    try:
        with urllib.request.urlopen(base_url + "/health", timeout=2) as r:
            if b"ok" in r.read():
                rec["error"] = ("port %d already serves a model; stop it first "
                                "(two instances evict each other's VRAM)" % port)
                if verbose:
                    print(json.dumps(rec, ensure_ascii=False))
                return rec
    except Exception:
        pass
    used = _vram_used()
    if used is not None and used > 4000:
        print("warning: %.0f MiB VRAM already in use before start (desktop/browser); "
              "close heavy GPU apps for clean numbers" % used, file=sys.stderr)

    log = open(logpath, "wb")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=(os.name != "nt"))
    try:
        if not _wait(base_url, proc, start_timeout):
            tail = ""
            try:
                with open(logpath, "r", encoding="utf-8", errors="replace") as f:
                    tail = f.read()[-1500:]
            except Exception:
                pass
            rec["error"] = "server failed to start"
            rec["log_tail"] = tail
            return rec
        rec["load_sec"] = round(time.time() - t0, 1)
        time.sleep(2)
        threading.Thread(target=_vram_sampler, args=(stop, peak), daemon=True).start()

        # warmup: first request pays cold start (CUDA graph capture, page faults)
        _post(base_url, {"prompt": "hello", "n_predict": 8, "cache_prompt": False})
        _post(base_url, {"prompt": PP, "n_predict": 32, "cache_prompt": False, "seed": seed})

        en, zh, pp = [], [], []
        for _ in range(rounds):
            d = _post(base_url, {"prompt": EN, "n_predict": n_predict, "seed": seed,
                                 "cache_prompt": False, "temperature": 0.6,
                                 "top_k": 20, "top_p": 0.95})
            en.append(d["timings"]["predicted_per_second"])
            d = _post(base_url, {"prompt": ZH, "n_predict": n_predict, "seed": seed,
                                 "cache_prompt": False, "temperature": 0.6,
                                 "top_k": 20, "top_p": 0.95})
            zh.append(d["timings"]["predicted_per_second"])
            d = _post(base_url, {"prompt": PP, "n_predict": 32, "cache_prompt": False,
                                 "seed": seed})
            pp.append(d["timings"]["prompt_per_second"])

        all_tg = en + zh
        rec.update({
            "tg_en": round(sum(en) / len(en), 2),
            "tg_zh": round(sum(zh) / len(zh), 2),
            "tg_avg": round(sum(all_tg) / len(all_tg), 2),
            "tg_min": round(min(all_tg), 2),
            "tg_max": round(max(all_tg), 2),
            "pp": round(sum(pp) / len(pp), 1),
        })
        rec["vram_mib"] = peak[0] or None
        rec["accept"] = _accept_rate(logpath)
    except Exception as e:
        rec["error"] = repr(e)[:300]
    finally:
        stop.set()
        _kill(proc)
        log.close()

    if verbose:
        print(json.dumps(rec, ensure_ascii=False))
    return rec


def _accept_rate(logpath):
    """Best-effort: speculative decoding acceptance reported in the log."""
    try:
        with open(logpath, "r", encoding="utf-8", errors="replace") as f:
            vals = [float(x) for x in re.findall(r"acceptance\s*=\s*([0-9.]+)", f.read())]
    except Exception:
        return None
    if not vals:
        return None
    tail = vals[-6:]
    return round(sum(tail) / len(tail), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=default_exe("cli"),
                    help="llama / llama-server (with .exe on Windows); "
                         "auto-installed if missing")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj")
    ap.add_argument("--base", default="")
    ap.add_argument("--extra", default="")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default="results.jsonl")
    a = ap.parse_args()
    rec = measure(a.exe, a.model, a.base, a.extra, a.port, a.rounds,
                  a.mmproj, a.label, os.path.dirname(os.path.abspath(a.out)) or ".")
    with open(a.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if "error" in rec:
        sys.exit(1)


if __name__ == "__main__":
    main()
