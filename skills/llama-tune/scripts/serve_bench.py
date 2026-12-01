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
from typing import Any, Dict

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


def _get_json(base_url, path, timeout=30):
    with urllib.request.urlopen(base_url + path, timeout=timeout) as r:
        return json.load(r)


def _tokenize(base_url, text, timeout=120):
    payload = json.dumps({"content": text, "add_special": False}).encode()
    req = urllib.request.Request(base_url + "/tokenize", data=payload,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.load(r)
    except Exception:
        return None
    toks = data.get("tokens") if isinstance(data, dict) else data
    return toks if isinstance(toks, list) else None


def _reported_ctx(base_url):
    try:
        data = _get_json(base_url, "/props", timeout=10)
    except Exception:
        return None
    settings = data.get("default_generation_settings") if isinstance(data, dict) else None
    if isinstance(settings, dict):
        for k in ("n_ctx", "ctx", "context_length"):
            v = settings.get(k)
            if isinstance(v, int) and v > 0:
                return v

    def walk(node, depth=0):
        if depth > 5:
            return None
        if isinstance(node, dict):
            for k, v in node.items():
                if str(k).lower() in ("n_ctx", "ctx", "ctx_size", "context_length") \
                        and isinstance(v, int) and v > 0:
                    return v
                found = walk(v, depth + 1)
                if found:
                    return found
        elif isinstance(node, list):
            for v in node:
                found = walk(v, depth + 1)
                if found:
                    return found
        return None
    return walk(data)


def with_ctx(base, ctx):
    """Force `ctx` into a base string, removing any existing -c/--ctx-size."""
    toks = shlex.split(base or "")
    out, i = [], 0
    while i < len(toks):
        tok = toks[i]
        if tok in ("-c", "--ctx-size") and i + 1 < len(toks):
            i += 2
            continue
        if tok.startswith("--ctx-size="):
            i += 1
            continue
        out.append(tok)
        i += 1
    out += ["-c", str(ctx)]
    return shlex.join(out)


def _long_prompt(n_words, seed=42):
    body = " ".join(["token"] * max(1, int(n_words)))
    return ("Summarize the following notes and report the final word.\n\n"
            + body + "\n\nFinal word?")


def _calibrated_prompt(base_url, target_tokens, seed=42):
    """Build a near-target-length prompt using /tokenize when available."""
    sample = _long_prompt(256, seed)
    sample_tokens = _tokenize(base_url, sample)
    ratio = (len(sample_tokens) / 256.0) if sample_tokens else 1.0
    ratio = max(0.1, ratio)
    n = max(1, int(target_tokens / ratio))
    prompt = _long_prompt(n, seed)
    actual = _tokenize(base_url, prompt)
    if actual:
        refined = len(actual) / float(n)
        if refined > 0 and abs(refined - ratio) > 0.15:
            n = max(1, int(target_tokens / refined))
            prompt = _long_prompt(n, seed)
            actual = _tokenize(base_url, prompt)
    return prompt, (len(actual) if actual else None)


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


def _probe_once(exe, model, base, extra, port, ctx, headroom, logdir, label,
                seed, start_timeout, n_predict, rounds, verbose=True):
    exe = ensure_llama(exe, role="server", verbose=verbose)
    base_url = "http://127.0.0.1:%d" % port
    rec: Dict[str, Any] = {"ctx": int(ctx), "requested_ctx": int(ctx),
                           "label": label or ("ctx-%d" % ctx)}
    try:
        with urllib.request.urlopen(base_url + "/health", timeout=2) as r:
            if b"ok" in r.read():
                rec["ok"] = False
                rec["error"] = ("port %d already serves a model; "
                                "stop it before probing" % port)
                return rec
    except Exception:
        pass

    cmd = [exe]
    if "server" not in os.path.basename(exe).lower():
        cmd.append("server")
    cmd += ["-m", model]
    cmd += shlex.split(with_ctx(base, ctx))
    cmd += shlex.split(extra or "")
    if "--host" not in cmd:
        cmd += ["--host", "127.0.0.1"]
    if "--port" not in cmd:
        cmd += ["--port", str(port)]
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", rec["label"])[:60]
    logpath = os.path.join(logdir, safe + ".log")
    peak = [0]
    stop = threading.Event()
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
            rec["ok"] = False
            rec["error"] = "server failed to start"
            rec["log_tail"] = tail
            return rec

        rec["reported_ctx"] = _reported_ctx(base_url)
        rec["load_sec"] = round(time.time() - t0, 1)
        time.sleep(1)
        threading.Thread(target=_vram_sampler, args=(stop, peak), daemon=True).start()

        target = max(64, int(ctx) - int(headroom))
        prompt, est_tokens = _calibrated_prompt(base_url, target, seed)
        timeout = min(1800, max(600, int(ctx) // 4))
        pp, tg, prompts, truncated = [], [], [], False
        for _ in range(max(1, int(rounds))):
            d = _post(base_url, {"prompt": prompt, "n_predict": n_predict,
                                 "cache_prompt": False, "temperature": 0,
                                 "seed": seed}, timeout=timeout)
            timings = d.get("timings", {})
            prompts.append(timings.get("prompt_eval_count")
                           or timings.get("prompt_tokens") or est_tokens)
            if timings.get("prompt_per_second"):
                pp.append(timings["prompt_per_second"])
            if timings.get("predicted_per_second"):
                tg.append(timings["predicted_per_second"])
            truncated = truncated or bool(d.get("truncated"))

        rec["prompt_tokens"] = prompts[-1] if prompts else est_tokens
        rec["target_tokens"] = target
        rec["pp"] = round(sum(pp) / len(pp), 1) if pp else None
        rec["tg"] = round(sum(tg) / len(tg), 2) if tg else None
        rec["vram_mib"] = peak[0] or None
        rec["truncated"] = truncated
        rec["ok"] = True
        if rec["reported_ctx"] and rec["reported_ctx"] < int(ctx):
            rec["ok"] = False
            rec["error"] = ("server reports n_ctx=%d < requested %d"
                            % (rec["reported_ctx"], int(ctx)))
        if truncated:
            rec["ok"] = False
            rec["error"] = "server truncated the near-full prompt"
        if rec["prompt_tokens"] and rec["prompt_tokens"] < target * 0.9:
            rec["ok"] = False
            rec["error"] = ("prompt only %d tokens (target %d); "
                            "trial is not a near-full-context test"
                            % (rec["prompt_tokens"], target))
    except Exception as e:
        rec["ok"] = False
        rec["error"] = repr(e)[:300]
    finally:
        stop.set()
        _kill(proc)
        log.close()
    rec["elapsed_sec"] = round(time.time() - t0, 1)
    if verbose:
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    return rec


def _choose_probe_ctx(trials, vram_limit_mib=0):
    ok = [r for r in trials if r.get("ok") and r.get("tg")]
    if not ok:
        return None
    pool = ok
    if vram_limit_mib:
        capped = [r for r in ok
                  if (r.get("vram_mib") or 0) <= 0.9 * float(vram_limit_mib)]
        if capped:
            pool = capped
    best_tg = max(r["tg"] for r in pool)
    near = [r for r in pool if r["tg"] >= 0.97 * best_tg]
    return max(near, key=lambda r: r["ctx"])["ctx"]


def probe_context(exe, model, base="", extra="", port=8098, ctx_values=None,
                  ctx_min=4096, ctx_max=0, align=1024, headroom=64,
                  logdir=".", label="ctx", seed=42, start_timeout=180,
                  n_predict=32, rounds=2, vram_limit_mib=0,
                  verbose=True) -> Dict[str, Any]:
    """Find the largest -c that survives a near-full prompt, then the fastest one.

    `max_ctx` is the largest passing trial. `best_ctx` is the largest trial
    whose tg stays within 3% of the best tg (and, if given, under 90% of the
    VRAM limit) - that is the value to ship when performance matters.
    """
    align = max(1, int(align))

    def snap(v):
        return max(align, (int(v) // align) * align)

    trials = []

    def trial(ctx):
        rec = _probe_once(exe, model, base, extra, port, ctx, headroom,
                          logdir, "%s-%d" % (label, ctx), seed,
                          start_timeout, n_predict, rounds, verbose)
        trials.append(rec)
        return rec

    if ctx_values:
        for ctx in sorted(set(snap(v) for v in ctx_values)):
            trial(ctx)
        ok = [r["ctx"] for r in trials if r.get("ok")]
        max_ctx = max(ok) if ok else None
    else:
        if not ctx_max:
            raise ValueError("probe_context needs ctx_max or ctx_values")
        lo, hi = snap(ctx_min), snap(ctx_max)
        if hi < lo:
            lo, hi = hi, lo
        first = trial(lo)
        max_ctx = lo if first.get("ok") else None
        if first.get("ok"):
            while lo + align <= hi:
                mid = snap((lo + hi) // 2)
                if mid <= lo:
                    mid = lo + align
                if mid > hi:
                    mid = hi
                rec = trial(mid)
                if rec.get("ok"):
                    lo = mid
                else:
                    hi = mid - align
            max_ctx = lo

    return {
        "mode": "values" if ctx_values else "binary",
        "align": align,
        "headroom": headroom,
        "n_predict": n_predict,
        "vram_limit_mib": vram_limit_mib,
        "max_ctx": max_ctx,
        "best_ctx": _choose_probe_ctx(trials, vram_limit_mib),
        "trials": trials,
    }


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
    ap.add_argument("--probe-context", action="store_true",
                    help="probe the largest usable -c instead of measuring throughput")
    ap.add_argument("--ctx-min", type=int, default=4096)
    ap.add_argument("--ctx-max", type=int, default=0,
                    help="upper bound from GGUF context_length (binary search mode)")
    ap.add_argument("--ctx-values", default="",
                    help="comma-separated explicit -c values (skips binary search)")
    ap.add_argument("--ctx-align", type=int, default=1024)
    ap.add_argument("--ctx-headroom", type=int, default=64,
                    help="tokens reserved for generation in the near-full prompt")
    ap.add_argument("--ctx-out", default="ctx-probe.json",
                    help="summary JSON for --probe-context")
    ap.add_argument("--vram-limit-mib", type=int, default=0,
                    help="optional VRAM cap; best_ctx stays under 90%% of it")
    a = ap.parse_args()

    logdir = os.path.dirname(os.path.abspath(a.out)) or "."
    os.makedirs(logdir, exist_ok=True)
    extra = a.extra
    if a.mmproj:
        extra = (extra + " --mmproj " + shlex.quote(a.mmproj)).strip()

    if a.probe_context:
        values = [int(x) for x in a.ctx_values.split(",") if x.strip()] or None
        result = probe_context(
            a.exe, a.model, a.base, extra, port=a.port,
            ctx_values=values, ctx_min=a.ctx_min, ctx_max=a.ctx_max,
            align=a.ctx_align, headroom=a.ctx_headroom, logdir=logdir,
            label="ctx", seed=42, start_timeout=180, n_predict=32,
            rounds=max(1, min(a.rounds, 3)),
            vram_limit_mib=a.vram_limit_mib)
        with open(a.out, "a", encoding="utf-8") as f:
            for trial in result["trials"]:
                f.write(json.dumps(trial, ensure_ascii=False) + "\n")
        summary_path = a.ctx_out
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(json.dumps({"max_ctx": result["max_ctx"],
                          "best_ctx": result["best_ctx"],
                          "trials": len(result["trials"]),
                          "summary": summary_path}, ensure_ascii=False))
        if result["max_ctx"] is None:
            sys.exit(1)
        return

    rec = measure(a.exe, a.model, a.base, extra, a.port, a.rounds,
                  a.mmproj, a.label, logdir)
    with open(a.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if "error" in rec:
        sys.exit(1)


if __name__ == "__main__":
    main()
