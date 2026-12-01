#!/usr/bin/env python3
"""Assemble report-spec.json from every measurement artifact (data-driven).

This is a SKELETON: it builds the coverage matrix, per-axis / per-group tables,
legality report, A/B evidence and the structured `launch` block from JSONL, so
no measured number can be hand-written or drift away from the raw data.

The prose (title, subtitle, verdict.items, scenario guidance) is model-specific
and marked EDIT ME below - fill it in after reading the generated tables, then
render with make_report.py. Never put a measured value into the prose by hand.

Usage
-----
  python scripts/build_report_spec.py --dir . --config config.json \
      --out report-spec.json [--final-json final.json] [--check]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_supplement import check_legality  # noqa: E402
from llama_env import default_exe, normalize_exe  # noqa: E402

# (category, parameter, alias, test level, source key, note)
COVERAGE = [
    ("一、GPU 卸载", "--n-gpu-layers", "-ngl", "bench", "ngl", ""),
    ("一、GPU 卸载", "--main-gpu", "-mg", "bench", "mg", "单卡仅作适用性验证"),
    ("一、GPU 卸载", "--split-mode", "-sm", "bench+probe", "sm", ""),
    ("一、GPU 卸载", "--tensor-split", "-ts", "probe", "tensor-split", "单卡 N/A"),
    ("一、GPU 卸载", "--flash-attn", "-fa", "bench", "fa", ""),
    ("一、GPU 卸载", "--no-kv-offload", "-nkvo", "bench", "nkvo", ""),
    ("一、GPU 卸载", "--override-tensor", "-ot", "probe", "override-tensor", "MoE 专用"),
    ("一、GPU 卸载", "--n-cpu-moe", "-ncmoe", "MoE", "ncmoe", "MoE 专用"),
    ("二、上下文/KV", "--ctx-size", "-c", "server", "ctx", ""),
    ("二、上下文/KV", "--cache-type-k", "-ctk", "bench", "ctk", ""),
    ("二、上下文/KV", "--cache-type-v", "-ctv", "bench", "ctv", ""),
    ("二、上下文/KV", "--parallel", "-np", "server", "np", ""),
    ("二、上下文/KV", "--n-depth", "-d", "bench", "d", "bench 版上下文深度"),
    ("三、Batch", "--batch-size", "-b", "bench", "b", ""),
    ("三、Batch", "--ubatch-size", "-ub", "bench", "ub", ""),
    ("四、CPU/亲和", "--threads", "-t", "bench", "t", ""),
    ("四、CPU/亲和", "--threads-batch", "-tb", "server", "tb", ""),
    ("四、CPU/亲和", "--cpu-mask", "-C", "bench", "C", ""),
    ("四、CPU/亲和", "--cpu-range", "-Cr", "server", "affinity", ""),
    ("四、CPU/亲和", "--cpu-strict", "—", "bench", "cpu_strict", ""),
    ("四、CPU/亲和", "--numa", "—", "global", "numa", "单路 CPU N/A"),
    ("四、CPU/亲和", "--poll", "—", "bench+server", "poll", ""),
    ("四、CPU/亲和", "--prio", "—", "global", "prio", ""),
    ("五、加载/映射", "--load-mode", "-lm", "bench+server", "load", ""),
    ("五、加载/映射", "--no-mmap", "—", "probe", "legacy --no-mmap", "构建已删除"),
    ("五、加载/映射", "--mlock", "—", "probe", "legacy --mlock", "构建已删除"),
    ("五、加载/映射", "--no-warmup", "—", "global+server", "no-warmup", ""),
    ("五、加载/映射", "--lazy-mode", "-lzm", "bench", "lzm", ""),
    ("五、加载/映射", "--repack", "-nr", "bench", "repack", ""),
    ("五、加载/映射", "--no-op-offload", "-nopo", "bench", "nopo", ""),
    ("五、加载/映射", "--no-host", "—", "bench", "no_host", ""),
    ("五、加载/映射", "--embeddings", "-embd", "bench", "embd", ""),
    ("六、其他/自适应", "--mul-mat-q", "—", "probe", "--mul-mat-q (build)", "构建无此参数"),
    ("六、其他/自适应", "--mmap-threshold", "—", "probe", "--mmap-threshold (build)", "构建无此参数"),
    ("六、其他/自适应", "--fit / -fitt / -fitc", "—", "global+server", "fit-target", ""),
    ("六、其他/自适应", "--spec-type", "—", "server", "spec", "bench 不支持"),
    ("六、其他/自适应", "--spec-draft-n-max", "—", "server", "spec", "bench 不支持"),
]

DEFAULT_FINAL = {
    "ngl": "999", "fa": "on", "c": "32768", "np": "1",
    "t": "8", "tb": "4", "b": "2048", "ub": "512",
    "ctk": "q8_0", "ctv": "q8_0",
    "spec_extra": "", "host": "127.0.0.1", "port": "8080",
}


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def last_by_key(rows, key):
    d = {}
    for r in rows:
        if key in r:
            d[r[key]] = r
    return d


def fmt_means(d):
    vals = [v for v in (d or {}).values() if isinstance(v, (int, float))]
    return "%.1f ~ %.1f" % (min(vals), max(vals)) if vals else "—"


# COVERAGE source key -> actual `group` names in server-results.jsonl.
# Names are NOT always identical: bench calls it "fit-target" (a global stage)
# while the server driver tags those rows `group: "fit"`. Always resolve through
# this map, otherwise a measured axis is falsely reported as 未覆盖.
SERVER_GROUP_ALIASES = {
    "ctx": ("ctx", "context"),
    "np": ("np",),
    "tb": ("tb",),
    "affinity": ("affinity",),
    "spec": ("spec",),
    "lm": ("lm", "load"),
    "warmup": ("warmup",),
    "poll": ("poll",),
    "fit-target": ("fit", "fit-target"),
}


def verdict_for(key, axis_map, probes, groups, globals_, ctx_probe=None):
    if key == "ctx" and ctx_probe and ctx_probe.get("trials"):
        return ("已实测·上下文探测",
                "max %s / best %s tokens，%d 档"
                % (ctx_probe.get("max_ctx"), ctx_probe.get("best_ctx"),
                   len(ctx_probe["trials"])))
    for gname in SERVER_GROUP_ALIASES.get(key, ()):
        if groups.get(gname):
            return "已实测·服务级", "%d 档" % len(groups[gname])
    if key == "ncmoe":
        return "已实测·MoE 分支", "见 MoE 表"
    if key in ("mg", "tensor-split", "override-tensor",
               "legacy --no-mmap", "legacy --mlock",
               "--mul-mat-q (build)", "--mmap-threshold (build)"):
        p = next((v for k, v in probes.items() if key in k), {})
        if p.get("errors"):
            return "不适用 / 不支持", "探针：%s" % p["errors"][0][:60]
        return "不适用 / 无收益", "探针：设备接受但单卡 / dense 下无作用"
    if key in ("numa", "prio", "no-warmup", "fit-target"):
        g = globals_.get(key, {})
        if g:
            return "已实测·进程级", "%s / %.1f%%" % (g.get("verdict", "?"),
                                                    g.get("spread_pct", 0))
    a = axis_map.get(key)
    if a:
        d = a.get("metrics", {}).get(a.get("pick", "tg"), {})
        return "已实测·bench", "%s / %.1f%% → %s" % (
            d.get("verdict", "?"), d.get("spread_pct", 0), a.get("chosen", "?"))
    return "未覆盖", "—"


def group_table(groups, group, head=None):
    rows = []
    for r in groups.get(group, []):
        rows.append([r["label"], r.get("extra", "") or "（基线）",
                     "%.2f" % r.get("tg_avg", 0), "%.1f" % r.get("pp", 0),
                     str(r.get("vram_mib") or "—"),
                     ("%.3f" % r["accept"]) if isinstance(r.get("accept"),
                                                          (int, float)) else "—"])
    return {"h2": head or group,
            "head": ["配置", "参数", "生成 t/s", "预填充 t/s",
                     "显存峰值 MiB", "接受率"], "rows": rows}


def ab_table(ab):
    rows = []
    for r in ab.get("runs", []):
        rows.append([r["batch"] + " · A", "%.2f" % r["mean_a"], "—",
                     "方向胜" if r["delta_pct"] < 0 else "—"])
        margin = abs(r["delta_pct"])
        call = "A 胜 (%.1f%%)" % margin if margin >= 3 else "TIE (<3%)"
        rows.append([r["batch"] + " · B", "%.2f" % r["mean_b"],
                     "%+.1f%%" % r["delta_pct"], call])
    comb = ab.get("combined", {})
    return {
        "id": "ab", "h2": "交替 A/B 定论（%d 批复现）" % len(ab.get("runs", [])),
        "lead": "3–8% 的接近差距必须交替 A B / B A 复现，不能只靠一次扫描排序。",
        "head": ["批次 · 配置", "生成 t/s", "B 相对 A", "严格判定"],
        "rows": rows,
        "note": (ab.get("method_note", "") + " 合计 %d/%d 对由 A 领先；%s"
                 % (comb.get("pairs_a_wins", 0), comb.get("pairs_total", 0),
                    comb.get("conclusion", ""))),
    }


def build_launch(cfg, final):
    f = dict(DEFAULT_FINAL)
    f.update(final)
    groups = [
        ["GPU 卸载 / 上下文", ["-ngl", f["ngl"], "-fa", f["fa"],
                            "-c", f["c"], "-np", f["np"]]],
        ["线程 / 批处理", ["-t", f["t"], "-tb", f["tb"],
                        "-b", f["b"], "-ub", f["ub"]]],
        ["KV cache", ["-ctk", f["ctk"], "-ctv", f["ctv"]]],
        ["服务 / 投机解码", (["--jinja", "--alias", "tuned"]
                          + (f["spec_extra"].split() if f["spec_extra"] else []))],
        ["监听", ["--host", f["host"], "--port", f["port"]]],
    ]
    args = [a for _, g in groups for a in g]
    mmproj = cfg.get("mmproj")
    mm = ' --mmproj "%s"' % mmproj if mmproj else ""
    exe = normalize_exe(cfg.get("exe_server") or default_exe("server"), "server")
    # Unified CLI needs the `server` subcommand; standalone binaries do not.
    # Quote the executable only, never the whole prefix (launchers do the same).
    exe_part = '"%s"' % exe if " " in exe and not exe.startswith('"') else exe
    prefix = exe_part if "server" in os.path.basename(exe).lower() else exe_part + " server"
    command = ('%s -m "%s"%s %s'
               % (prefix, cfg["model"], mm, " ".join(args)))
    launch = {"exe": exe, "model": cfg["model"],
              "command": command, "groups": groups}
    if mmproj:
        launch["mmproj"] = mmproj
    return launch, command


def validate(spec, legality_errors):
    issues = []
    cov = next((t for t in spec["tables"] if t.get("id") == "coverage"), None)
    if not cov:
        issues.append("missing coverage table")
    else:
        n = sum(1 for r in cov["rows"] if r[4] == "未覆盖")
        if n:
            issues.append("coverage matrix has %d uncovered rows" % n)
    if legality_errors:
        issues.append("final base illegal: " + "; ".join(legality_errors))
    launch = spec.get("launch", {})
    joined = " ".join(a for _, g in launch.get("groups", []) for a in g)
    if launch.get("command") and joined not in launch["command"]:
        issues.append("launch.command does not match launch.groups")
    return issues


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=".", help="work directory with all artifacts")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--out", default="report-spec.json")
    ap.add_argument("--final-json", help="JSON overrides for the final command")
    ap.add_argument("--coverage", help="JSON override for the COVERAGE list")
    ap.add_argument("--ctx-probe", default="ctx-probe.json",
                    help="summary from serve_bench.py --probe-context")
    ap.add_argument("--check", action="store_true",
                    help="print acceptance issues and exit non-zero on failure")
    a = ap.parse_args()

    def P(name):
        return os.path.join(a.dir, name)

    cfg = load_json(P(a.config)) or load_json(a.config)
    if not cfg:
        sys.exit("config.json not found (looked in %s)" % a.dir)
    if a.coverage:
        with open(a.coverage, "r", encoding="utf-8") as f:
            cov = json.load(f)
    else:
        cov = COVERAGE
    # config.json may carry the final values directly; --final-json overrides.
    final = dict(cfg.get("final", {}))
    if a.final_json:
        with open(a.final_json, "r", encoding="utf-8") as f:
            final.update(json.load(f))
    ctx_probe = load_json(P(a.ctx_probe), {}) or {}
    if not isinstance(ctx_probe, dict):
        ctx_probe = {}
    if str(final.get("c", "")).strip().lower() in ("auto", "", "none"):
        chosen_ctx = ctx_probe.get("best_ctx") or ctx_probe.get("max_ctx")
        final["c"] = str(chosen_ctx) if chosen_ctx else DEFAULT_FINAL["c"]

    bench = load_jsonl(P("results/stages.jsonl"))
    supp = load_jsonl(P("results-supplement/stages.jsonl"))
    moe = load_jsonl(P("results-moe/stages.jsonl"))
    srv = load_jsonl(P("server-results.jsonl"))
    ab = load_json(P("ab-runs.json"), {}) or {}
    if not isinstance(ab, dict):
        ab = {}

    all_bench = bench + supp
    axis_map = last_by_key(all_bench, "axis")
    probes = {r.get("label", ""): r for r in all_bench if r.get("type") == "probe"}
    globals_ = {r.get("label", ""): r for r in all_bench if r.get("type") == "global"}
    groups = {}
    for r in srv:
        if "error" not in r:
            groups.setdefault(r.get("group", "misc"), []).append(r)

    # The main summary may carry a bogus adopted flag; prefer the clean one.
    clean_base = (load_json(P("results/summary.json")) or {}).get("final_base", "")
    supp_sum = load_json(P("results-supplement/summary.json"))
    if supp_sum:
        clean_base = supp_sum.get("final_base", clean_base)
    # The bench coordinate-descent end point is ALLOWED to be illegal: it is a
    # raw search result (e.g. -b 1024 -ub 2048) that the server-level A/B later
    # corrects. Record it, but do not fail acceptance on it.
    base_errors, base_warnings = check_legality(clean_base)

    cov_rows = []
    for cat, param, alias, level, key, note in cov:
        status, detail = verdict_for(key, axis_map, probes, groups,
                                     globals_, ctx_probe)
        cov_rows.append([cat, param, alias, level, status, detail, note or "—"])

    axis_rows = []
    for key, r in axis_map.items():
        if "metrics" not in r:
            continue
        pp, tg = r["metrics"].get("pp", {}), r["metrics"].get("tg", {})
        d = r["metrics"].get(r.get("pick", "tg"), {})
        axis_rows.append([
            key, ",".join(str(v) for v in r.get("values", [])),
            fmt_means(pp.get("means")), fmt_means(tg.get("means")),
            "%.1f%%" % d.get("spread_pct", 0) if d else "—",
            d.get("verdict", "—") if d else "—", str(r.get("chosen", "—"))])

    probe_rows = [[label, "OK" if r.get("ok") else "不可用",
                   (r.get("errors") or [""])[0][:110] or "—"]
                  for label, r in probes.items()]
    for r in srv:
        if r.get("group") == "probe":
            probe_rows.append([r.get("label", "?") + " (server)",
                               "不可用" if "error" in r else "OK",
                               str(r.get("error") or "—")[:110]])

    launch, command = build_launch(cfg, final)
    # Acceptance is about what we DELIVER, not what the raw search produced.
    # Feed only the flag groups (no Windows paths) so shlex stays clean.
    flag_str = " ".join(x for _, g in launch.get("groups", []) for x in g)
    errors, warnings = check_legality(flag_str)
    if ctx_probe.get("best_ctx") and str(final["c"]) == str(ctx_probe["best_ctx"]):
        warnings = [w for w in warnings if "may exceed the KV budget" not in w]
    tables = [
        {"id": "coverage", "h2": "参数覆盖矩阵（验收表）",
         "head": ["类别", "参数", "简写", "测试层级", "状态", "判定/幅度", "备注"],
         "rows": cov_rows,
         "note": "「已实测」= 有同批次数据；NOISE 表示差异 <3%。"},
        {"id": "axes", "h2": "bench 逐轴扫描结论",
         "head": ["轴", "取值", "pp 均值区间 t/s", "tg 均值区间 t/s",
                  "spread", "判定", "采纳"], "rows": axis_rows},
        dict(id="spec", h2="投机解码（服务级）",
             **{k: v for k, v in group_table(groups, "spec").items()
                if k != "h2"}),
        {"id": "probes", "h2": "能力探针（构建/设备是否接受）",
         "head": ["探针", "结果", "错误/说明"], "rows": probe_rows},
        {"id": "global", "h2": "进程级参数（交替 A B / B A）",
         "head": ["阶段", "各档均值 t/s", "spread", "判定", "结论"],
         "rows": [[k, str(v.get("means", {})),
                   "%.1f%%" % v.get("spread_pct", 0), v.get("verdict", "—"),
                   "采纳 " + str(v.get("winner")) if v.get("adopted") else "无差异"]
                  for k, v in globals_.items()]},
    ]
    if ctx_probe.get("trials"):
        ctx_rows = []
        for r in ctx_probe["trials"]:
            ctx_rows.append([
                r.get("ctx"), "OK" if r.get("ok") else "FAIL",
                r.get("reported_ctx") or "—", r.get("prompt_tokens") or "—",
                r.get("tg") if r.get("tg") is not None else "—",
                r.get("pp") if r.get("pp") is not None else "—",
                r.get("vram_mib") or "—",
                str(r.get("error") or r.get("warning") or "—")[:80]])
        tables.append({
            "id": "ctx-probe", "h2": "上下文上限探测（近满 prompt）",
            "head": ["-c", "结果", "服务上报 n_ctx", "实测 prompt tokens",
                     "生成 t/s", "预填充 t/s", "显存峰值 MiB", "备注"],
            "rows": ctx_rows,
            "note": ("max_ctx=%s / best_ctx=%s；best_ctx 取 tg 与最优差 <3%% "
                     "且显存余量达标的最大档。"
                     % (ctx_probe.get("max_ctx"), ctx_probe.get("best_ctx")))})
    for g in ("ctx", "kv", "tb", "np", "bu", "fa", "lm", "affinity",
              "warmup", "poll", "fit"):
        if groups.get(g):
            tables.append(group_table(groups, g))
    if ab.get("runs"):
        tables.append(ab_table(ab))
    if moe:
        tables.append({"id": "moe", "h2": "MoE 分支 -ncmoe",
                       "head": ["轴", "取值", "说明"],
                       "rows": [[str(r.get("axis")), str(r.get("values")),
                                 str(r.get("chosen", "—"))]
                                for r in moe if r.get("axis") == "ncmoe"]})

    spec = {
        "title": "EDIT ME · llama.cpp 全参数实测",
        "subtitle": "EDIT ME · 用一句话写清瓶颈与唯一大杠杆；数字必须从下表读取。",
        "meta": ["EDIT ME · BENCH DATE / GPU / CPU / BUILD / METHOD"],
        "readout": {
            "big": "EDIT ME", "unit": "t/s · 最佳配置服务级生成速度",
            "dl": [["最终命令", command],
                   ["bench 迭代终点（干净）", clean_base or "—"]],
            "cap": "EDIT ME · 带宽天花板与达成率结论。",
        },
        "tables": tables,
        "verdict": {
            "h2": "结论与最佳参数组合",
            "items": [
                "EDIT ME · 带宽天花板 / 等效带宽 / 达成率。",
                "EDIT ME · 全量 GPU 卸载与 KV 位置。",
                "EDIT ME · 投机解码增益（务必用同批次对照计算）。",
                "EDIT ME · KV 精度按显存公式而非短 prompt 峰值取值。",
                "EDIT ME · 噪声轴清单与按显存/稳定性取值的理由。",
            ],
            "commands": command,
        },
        "footer": ("EDIT ME · 记录跨批次漂移、同批次对照口径、"
                   "n_predict 差异（server_stages 常用 96 / ab_test 默认 300）。"),
        "launch": launch,
        "_legality": {
            "bench_base_errors": base_errors,
            "bench_base_warnings": base_warnings,
            "final_errors": errors,
            "final_warnings": warnings,
            "note": ("bench 迭代终点含伪最优，已按服务级实测在交付命令中修正"
                     if base_errors and not errors else ""),
        },
    }
    if ab.get("combined"):
        spec["verdict"]["items"].append(ab["combined"]["conclusion"])
    if ctx_probe.get("trials"):
        max_ctx = ctx_probe.get("max_ctx")
        best_ctx = ctx_probe.get("best_ctx")
        spec["readout"]["dl"].insert(
            1, ["上下文探测", "max %s / best %s tokens" % (max_ctx, best_ctx)])
        spec["verdict"]["items"].insert(
            0, "上下文：近满 prompt 服务级探测 max %s tokens，"
               "交付 -c %s（tg 3%% 阈值 + 显存余量内取最大）"
               % (max_ctx, final["c"]))

    out_path = P(a.out)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=2)
    print("wrote %s | axes=%d coverage=%d server=%d probes=%d tables=%d"
          % (out_path, len(axis_rows), len(cov_rows), len(srv),
             len(probe_rows), len(tables)))
    if base_errors:
        print("LEGALITY (bench base, corrected in final):", "; ".join(base_errors))
    if errors:
        print("LEGALITY ERRORS (final command):", "; ".join(errors))
    if warnings:
        print("LEGALITY WARNINGS (final command):", "; ".join(warnings))

    issues = validate(spec, errors)
    if a.check:
        for i in issues:
            print("  FAIL:", i)
        print("  NOTE: EDIT ME placeholders are expected in the skeleton; "
              "fill in the prose before delivering report.html")
        sys.exit(1 if issues else 0)


if __name__ == "__main__":
    main()
