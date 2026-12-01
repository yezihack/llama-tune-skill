#!/usr/bin/env python3
"""Dump the GGUF fields needed to reason about KV cache size and MTP support.

KV/token = 2 x block_count x head_count_kv x key_length x bytes_per_element
and the presence of nextn tensors decides whether --spec-type draft-mtp works.

Usage:  python inspect_model.py path/to/model.gguf
"""
import glob
import os
import struct
import subprocess
import sys

WANT = ("block_count", "head_count", "head_count_kv", "key_length", "value_length",
        "embedding_length", "context_length", "feed_forward_length", "nextn",
        "expert_count", "expert_used_count", "expert_intermediate_count")


def resolve_model(path):
    """Accept a .gguf file OR a directory (pick the largest .gguf = most complete).

    The skill entry points take `--model <dir-or-file>` so the user can point
    at a folder of quant variants and we auto-select. Returns an absolute path.
    """
    import glob
    import os
    path = os.path.expanduser(path)
    if os.path.isdir(path):
        cands = sorted(glob.glob(os.path.join(path, "*.gguf")),
                       key=lambda p: os.path.getsize(p), reverse=True)
        if not cands:
            sys.exit("no .gguf file found under %s" % path)
        if len(cands) > 1:
            print("# picked largest of %d gguf files: %s"
                  % (len(cands), os.path.basename(cands[0])), file=sys.stderr)
        return cands[0]
    if not os.path.isfile(path):
        sys.exit("not a file or directory: %s" % path)
    return path


def is_moe(kv):
    arch = (kv.get("general.architecture") or "").lower()
    if "moe" in arch:
        return True
    if "expert_count" in kv or "expert_used_count" in kv:
        return True
    return any("expert" in k.lower() for k in kv)


def _rd_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def _rd_val(f, t):
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
           7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    if t in fmt:
        return struct.unpack(fmt[t], f.read(struct.calcsize(fmt[t])))[0]
    if t == 8:
        return _rd_str(f)
    if t == 9:
        at = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        return [_rd_val(f, at) for _ in range(n)]
    raise ValueError("gguf type %d" % t)


def read_gguf_kv(path):
    """Return (kv_dict, nextn_tensor_count) parsed from the GGUF header."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            sys.exit("not a gguf file")
        f.read(4)
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]
        kv = {}
        for _ in range(n_kv):
            k = _rd_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            kv[k] = _rd_val(f, t)
        nextn = 0
        for _ in range(n_tensors):
            name = _rd_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            f.read(8 * nd)
            f.read(4)
            f.read(8)
            if "nextn" in name:
                nextn += 1
    return kv, nextn


def _free_vram():
    """Return (total, free) MiB from nvidia-smi, or (None, None)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout or ""
        line = out.strip().splitlines()[0]
        total, free = [float(x.strip()) for x in line.split(",")[:2]]
        return total, free
    except Exception:
        return None, None


def main(path, free_vram_mib=None, reserve_mib=1024, parallel=1):
    path = resolve_model(path)
    print("model file        : %s" % path)
    print("file size         : %.2f GiB" % (os.path.getsize(path) / 1024**3))
    kv, nextn = read_gguf_kv(path)

    arch = kv.get("general.architecture", "?")
    get = lambda s: next((v for k, v in kv.items() if s in k and not isinstance(v, list)), None)
    moe = is_moe(kv)
    print("architecture      : %s" % arch)
    print("MoE model         : %s" % ("YES - expert routing, needs -ncmoe tuning"
                                      if moe else "no (dense)"))
    for s in WANT:
        v = get(s)
        if v is not None:
            print("%-18s: %s" % (s, v))
    print("nextn tensors     : %d" % nextn)

    max_ctx = get("context_length") or get("max_position_embeddings")
    if max_ctx:
        print("model max ctx     : %s tokens (hard cap from GGUF metadata)" % max_ctx)
    else:
        print("model max ctx     : unknown - probe with serve_bench --probe-context")

    blocks = get("block_count")
    kvh = get("head_count_kv")
    kl, vl = get("key_length"), get("value_length")
    if blocks and kvh and kl and vl:
        # main layers only: the nextn/MTP head is not a cacheable transformer layer
        main = blocks - (get("nextn") or 0)
        elem = main * kvh * (kl + vl)          # K: kvh*kl  +  V: kvh*vl, per layer
        print("\nKV layers        : %d (block_count %d - nextn %d)"
              % (main, blocks, blocks - main))
        print("KV per token     : %d elements" % elem)
        free = free_vram_mib
        if free is None:
            _, free = _free_vram()
        weight_mib = os.path.getsize(path) / 1024**2
        budget_mib = (None if free is None else
                      max(0.0, float(free) - float(reserve_mib) - weight_mib))
        print("\nKV budget         : free %s - reserve %.0f - weights %.0f = %s MiB (np=%d)"
              % ("?" if free is None else "%.0f" % free, reserve_mib, weight_mib,
                 "?" if budget_mib is None else "%.0f" % budget_mib, parallel))
        for name, b in (("f16", 2.0), ("q8_0", 34 / 32), ("q4_0", 18 / 32)):
            kib = elem * b / 1024
            cap = int(budget_mib * 1024 / (kib * max(1, parallel))) if budget_mib else 0
            if max_ctx:
                cap = min(cap, int(max_ctx)) if cap else int(max_ctx)
            print("  %-5s %7.1f KiB/token   32K %5.2f GiB  max-ctx %5.2f GiB  cap %s tokens"
                  % (name, kib, kib * 32768 / 1024 / 1024,
                     kib * int(max_ctx) / 1024 / 1024 if max_ctx else 0,
                     cap or "?"))
        print("  cap is theoretical (GGUF + VRAM); confirm with serve_bench --probe-context")
    print("\nMTP spec decoding: %s" % ("available (nextn head present)" if nextn
                                       else "NOT available - use ngram-simple or a draft model"))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("model", help=".gguf file or a directory containing one")
    ap.add_argument("--free-vram-mib", type=float, default=None,
                    help="VRAM available to llama in MiB (default: nvidia-smi free)")
    ap.add_argument("--reserve-mib", type=float, default=1024,
                    help="headroom for compute buffers / mmproj, default 1024")
    ap.add_argument("--parallel", type=int, default=1,
                    help="server slots sharing the KV budget, default 1")
    a = ap.parse_args()
    main(a.model, free_vram_mib=a.free_vram_mib,
         reserve_mib=a.reserve_mib, parallel=a.parallel)
