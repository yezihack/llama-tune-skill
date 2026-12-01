# 全参数实测 Playbook（端到端工程化流程）

> 适用场景：用户要求「把影响性能的参数尽可能都测到」「不搞基准、用不同参数不断
> 组合得出最佳组合」「技能升级 + 全实测 + 报告」。只要快速调一两个参数，走
> `SKILL.md` 第 2 步即可，不必启动本流程。

本 playbook 把一次完整调优拆成 **8 个阶段、1 份产物契约、1 张覆盖矩阵验收表**。
核心思想：**测什么先列全 → 分层测 → 每层的结论只作为下一层的初筛 →
所有报告数字从 JSONL 反推 → 交付前跑合法性闸与验收清单**。

---

## 0. 三条不可协商的前提

1. **独占 GPU**。开始前确认没有第二个 `llama server`（Windows 用 `where llama`，
   Linux/macOS 用 `which llama` 先定位程序）：
   ```bash
   netstat -ano | grep -E ":(8080|8099)\s" | grep LISTENING   # Windows / Linux 通用
   lsof -iTCP:8080 -sTCP:LISTEN                              # macOS / Linux 备选
   nvidia-smi --query-gpu=memory.used --format=csv,noheader   # 桌面常驻 < 3 GiB 才算干净
   tasklist | grep -i llama                                   # Windows
   ps aux | grep -i llama                                     # Linux / macOS
   ```
   第二个实例不会报错，只会把第一个的显存驱逐到共享内存（Windows 上尤其明显），
   双方数字作废。若用户说「已关闭」但检测仍在，**以检测结果为准，再问一次**，不要直接开跑。
   `serve_bench.measure()` 自带端口 + 显存预检，但编排层仍要自己查一遍。
2. **采样参数不进清单**：`--temp` / `--top-p` / `--top-k` / `seed` 只影响输出内容或
   可复现性。`seed` 仅用于固定服务级测量，不是性能轴。
3. **覆盖矩阵先行**。在跑任何 bench 之前，先按 `parameter-map.md` 把所有参数列进
   `COVERAGE`，每项标注「在哪一层测 / 预期状态」。这份表既是测试计划，也是最后
   「是否都测到了」的验收依据；**验收时 `未覆盖` 必须为 0**。

---

## 1. 目录布局与产物契约

工作区建一个独立目录（本次为 `llama-full-tune/`），所有中间产物落盘、可复算。

| 文件 | 生产者 | 消费者 | 关键字段 |
|---|---|---|---|
| `config.json` | 手工（复制模板改路径） | 所有编排脚本 | `exe_server` `exe_bench` `model` `mmproj` `base` `port`，`final.c=auto` |
| `ctx-trials.jsonl` | `serve_bench.py --probe-context` | 排错 / 报告 | `ctx` `ok` `reported_ctx` `prompt_tokens` `tg` `pp` `vram_mib` |
| `ctx-probe.json` | `serve_bench.py --probe-context` | `server_stages.py` / `build_report_spec.py` | `max_ctx` `best_ctx` `trials[]` |
| `plan.json` | 手工/模板 | `iterative_tune.py` | `exe` `model` `base` `p` `n` `r` `passes` `stages[]` |
| `results/stages.jsonl` | `iterative_tune.py` | `build_report_spec.py` | `axis` `values` `metrics.{pp,tg}.means` `verdict` `chosen` |
| `results/summary.json` | `iterative_tune.py` | `make_supplement.py` | `final_base` `elapsed_sec` |
| `plan-supplement.json` | `make_supplement.py` | `iterative_tune.py` | 同上，`passes: 1` + 待重跑轴 |
| `results-supplement/summary.json` | `iterative_tune.py` | 报告 | **干净的 `final_base`**（优先于主 summary） |
| `plan-moe.json` / `results-moe/` | `make_supplement.py` | 报告 | MoE 分支 `-ncmoe` 曲线（仅 dense 主模型时补测） |
| `server-stages.json` | 手工/模板 | `server_stages.py` | `label` `group` `base?` `extra?` `rounds?` |
| `server-results.jsonl` | `server_stages.py` | 报告 / `run_ab.py` | `tg_avg` `pp` `vram_mib` `accept` `group` `extra` |
| `server-logs/*.log` | `serve_bench.py` | 排错 / 接受率 | `acceptance=`、启动失败堆栈 |
| `ab-result.txt` / `ab-runs.json` | `run_ab.py` | 报告 | 每批 A/B 的成对结果与合并判定 |
| `report-spec.json` | `build_report_spec.py` | `make_report.py` + `make_launchers.py` | `tables[]` `verdict` `readout` `launch` |
| `report.html` | `make_report.py` | 交付 | — |
| `launch-tuned.bat` / `.ps1` / `.sh` | `make_launchers.py` | 交付 | 从 `launch` 块生成，命令与报告逐字一致；`.sh` 供 Linux/macOS |

**契约要点**：JSONL 是唯一事实源。任何数字只从 JSONL / summary 读取，禁止在报告里
手写测量值；`report-spec.json` 里的 `launch.command` 必须与 `launch.groups` 拼出的
命令一致；启动脚本必须从同一个 `launch` 块生成。

---

## 2. 八阶段编排

### S0 · 环境与构建探测
```bash
nvidia-smi --query-gpu=name,memory.total,clocks.mem --format=csv
llama --version                                     # Windows 用 llama.exe
python scripts/inspect_model.py <model-or-dir> --parallel 1   # dense/MoE/MTP/层数 + model max ctx + KV cap
llama bench --help  | grep -iE "load-mode|mul-mat-q|no-warmup|fit|poll|cpu-mask"
llama server --help | grep -iE "threads-batch|parallel|fit|spec-type|cpu-range"
```
平台差异与自动安装见 `SKILL.md` 「环境」一节；检测不到 llama 时脚本会自动运行
`curl -LsSf https://llama.app/install.sh | sh` 或
`irm https://llama.app/install.ps1 | iex`。
产物：一段环境摘要（GPU 型号/带宽、CPU 核数、build 版本、模型架构与体积、
`model max ctx`、各 KV 精度的理论 cap）。
闸口：算出理论天花板 `带宽 ÷ 权重体积`；`inspect_model.py` 判定 MoE 则 S4 必跑。

### S1 · 覆盖矩阵 + 参数探针
把六类参数 + 附加轴列成 `COVERAGE`（本次 37 项），每项给出
`(类别, 参数, 简写, 测试层级, source_key, 备注)`。对「可能不被构建接受」的参数
先做 `type: "probe"` 单调用，记录 `ok` / `errors`，**不进采纳流程**。

产物：覆盖矩阵初稿、probe 结果。闸口：判定单卡 / dense / 单路 CPU 的 N/A 轴。

### S2 · bench 主扫描（坐标下降，`passes=2`）
```bash
python scripts/iterative_tune.py --plan plan.json --out-dir results/
```
从当前最优出发，一次只动一个轴、采纳胜者、再扫下一个轴；第二遍捕捉交互。
`sweep` / `global` / `probe` 三类阶段的抗漂移手段见 SKILL.md 2b。
**已知 N/A 轴（单卡 `-mg` 等）不要放进采纳流程**，只留 probe——一次误采纳会
毒化后续全部阶段（本次 `-mg 1` 让 pass2 的 `-sm` 整批报 `invalid main_gpu`）。

产物：`results/stages.jsonl`（本次 47 行）、`results/summary.json`。
闸口：检查各轴绝对基线是否随阶段号整体漂移；有漂移则整遍重跑，不保留采纳值。

### S3 · 补充重跑（污染轴 / 非法值修回）
```bash
python scripts/make_supplement.py --summary results/summary.json \
  --fix "-mg=0" --rerun "repack,nopo,sm,b,ub" --out plan-supplement.json
python scripts/iterative_tune.py --plan plan-supplement.json --out-dir results-supplement/
```
`make_supplement.py` 强制修回非法 flag、把 OOM/失败轴排进重跑计划、可另生成 MoE 计划。
产物：`results-supplement/summary.json` 的干净 `final_base`。
闸口：`-ub ≤ -b`、单卡 `-mg 0`、dense 不带 `-ncmoe`/`-ot`、`-np × ctx` 不超预算。

### S4 · MoE 分支（仅 dense 主模型需要补齐覆盖时）
换一个真正的 MoE GGUF，扫 `-ncmoe`，把「MoE-only 参数」从 `未覆盖` 变成有结论。
注意先判 M0 前提：模型装得下显存时 `-ncmoe` 是纯负担。

### S5 · 服务级固定种子验证

S5a · 先探测上下文（不可跳过）：

```bash
python scripts/serve_bench.py --exe llama --model <model-or-dir> \
  --base "<clean base without -c>" --probe-context \
  --ctx-max <model max ctx> --ctx-min 4096 --ctx-align 1024 \
  --out ctx-trials.jsonl --ctx-out ctx-probe.json
python scripts/server_stages.py --config config.json \
  --stages server-stages.json --out server-results.jsonl --logdir server-logs/ \
  --ctx-probe ctx-probe.json
```

`server_stages.py` 会把 `ctx-probe.json` 的 `best_ctx` 强制写进每一档的 `-c`
（包括模板里写死的 `ctx-8192/32768/65536`），保证 KV 与显存口径和最终命令一致。
要手动覆盖用 `--force-ctx N`。测 bench 无对应参数的轴：`-tb` `-np` `-c` `-Cr`
`-fa` KV `-b/-ub` `-lm` `--poll` `--no-warmup` `--fit` `--spec-*` 以及 server
侧 probe。**一次只跑一个实例**。每档 `rounds=1~2`、`n_predict=96~256`，
本次 41 档约 15 分钟。

闸口：
- `ctx-probe.json` 已产出 `max_ctx` / `best_ctx`；`server-results.jsonl` 每档
  `ctx_override` 与交付 `-c` 一致（未传 `--ctx-probe` 时此项改为手工核对）。
- 每档都要有紧邻对照组（如 `--spec-type none`），**增益用同批次对照算**；
- 记录 `vram_mib` 与 `accept`，KV 精度按显存公式而非短 prompt 峰值取值；
- 若中途出现整体漂移，报告里同时列「同批次对照」与「独立基线（sanity check）」。

### S6 · 交替 A/B 定论
```bash
python scripts/run_ab.py --config config.json --server-results server-results.jsonl \
  --group spec --out ab-result.txt
```
自动取 top2、排除 `ngram-cache` 与控制组，差距落在 3–8% 才触发
`ab_test.py` 的 A B / B A。多批复现时把每批写入 `ab-runs.json`（数组），
报告给出**合并方向计数**与严格判定；同向但 <3% 判 TIE，选更省的配置，不夸大差距。

### S7 · 汇总 → 报告 → 启动脚本 → 验收
```bash
python scripts/build_report_spec.py --dir . --out report-spec.json   # 项目侧按模型改文案
python scripts/make_report.py --spec report-spec.json --out report.html
python scripts/make_launchers.py --spec report-spec.json --out-dir .
```
`build_report_spec.py` 只提供骨架（覆盖矩阵状态推导、合法性闸、同类表格、
`launch` 块）；**结论文案按模型改写**，但数字必须来自 JSONL。
`make_launchers.py` 从 `launch.groups` 生成 `.bat`（`^` 续行）、`.ps1`（反引号续行）
与 `.sh`（反斜杠续行，Linux/macOS），保证与报告命令一致。

---

## 3. 计划文件 schema

### `config.json`（所有编排脚本共用）
```json
{
  "exe_server": "llama",
  "exe_bench":  "llama",
  "model":      "/path/to/models/model.gguf",
  "mmproj":     "/path/to/models/mmproj.gguf",
  "base":       "-ngl 999 -fa on -c 32768 -np 1 -t 8 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 --jinja",
  "port":       8099,
  "n_predict":  96,
  "rounds":     1,
  "seed":       42,
  "python":     ""
}
```
`python` 留空表示用当前解释器（`sys.executable`），避免 Windows/Linux 的
`python` / `python3` 命名差异。`exe_*` 用统一 `llama` CLI（Windows 为 `llama.exe`），
也可填绝对路径或独立 `llama-server` / `llama-bench`；缺失时自动安装。`mmproj` 可省略；若测量时加载了
mmproj，交付命令也要带，否则显存口径不一致。`final.c` 写 `"auto"` 时，
`build_report_spec.py` 自动采用 `ctx-probe.json` 的 `best_ctx`；写成具体数字则覆盖 auto。

### `server-stages.json`
```json
[
  {"label": "base-q8-32768", "group": "baseline", "rounds": 2},
  {"label": "tb-4",  "group": "tb",  "extra": "-tb 4"},
  {"label": "ctx-65536", "group": "ctx",
   "base": "-ngl 999 -fa on -np 1 -t 8 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 --jinja",
   "extra": "-c 65536"},
  {"label": "spec-mtp-n2", "group": "spec",
   "extra": "--spec-type draft-mtp --spec-draft-n-max 2", "rounds": 2},
  {"label": "probe-legacy-mlock", "group": "probe",
   "extra": "--mlock", "start_timeout": 30}
]
```
`base` 省略则用 `config.base`。**对照组 `spec-none` 必须紧邻 spec 组**。

### `plan.json`
见 `templates/plan-full.json`；字段说明见 SKILL.md 2b。

---

## 4. 口径纪律（本次实测踩过的坑）

| 坑 | 正确做法 |
|---|---|
| 把 `-c 32768` 当通用值 | GGUF `context_length` 定硬上限，`serve_bench --probe-context` 定 `max_ctx`/`best_ctx`，所有服务级阶段用同一个 `-c` |
| 跨批次漂移（本次约 6%）伪装成 REAL 增益 | 看每轴绝对基线是否随阶段号单调漂移；增益用同批次对照 |
| 固定种子 + 重复 prompt 喂出 `ngram-cache` 假收益 | 从「最佳配置」候选中剔除，只在表里展示 |
| `spec` 表与 A/B 的绝对 t/s 差一截 | 服务级 `n_predict=96`、A/B 默认 `300`；**两组绝对值不可比**，只有同批次内 A/B 差值有意义，写进页脚 |
| 4.1% 差距直接宣布胜者 | 两批交替 A/B；方向 4/4 但第二批 <3% → 严格判 TIE，按「更省」取值 |
| 独立扫产出 `-b 1024 -ub 2048` | 交付前跑合法性闸，并用服务级 `bu` 组复核 |
| 单卡误采纳 `-mg 1` | N/A 轴只 probe；补充计划强制修回 |
| KV 精度按服务级峰值显存取 | 固定 prompt 只有约 4K token、没填满 32K 预分配 KV，峰值几乎相同；按公式取（32K：f16 4.00 GiB / q8_0·q8_0 2.12 GiB / q8_0·q4_0 1.6 GiB） |
| 只因为「生成没变快」就关 `-fa` | f16 KV@32K 下 `-fa off` 峰值 15829 MiB vs `on` 11691 MiB，是显存刚需 |

---

## 5. 验收清单（交付前逐条打勾）

- [ ] 覆盖矩阵 `未覆盖 == 0`；每项有「已实测 / 不适用 / 构建不支持 / 仅服务级」之一
- [ ] `ctx-probe.json` / `ctx-trials.jsonl` 存在，`max_ctx` / `best_ctx` 非空
- [ ] `server-results.jsonl` 每档 `ctx_override` == 交付 `-c` == 启动脚本 `-c`
- [ ] 主扫描、补充扫描、服务级、A/B 的 JSONL 全部存在且非空
- [ ] `final_base` 取自 **补充** summary（已剔除非法 flag）
- [ ] 组合合法性闸通过：`-ub ≤ -b`、`-ngl ≤ 层数`、单卡 `-mg 0`、`-np × ctx` 不超预算
- [ ] 报告里所有测量数字由脚本从 JSONL 反推，无硬编码
- [ ] 增益用同批次对照；页脚写明跨批次漂移与 `n_predict` 差异
- [ ] `ngram-cache` 未参与最佳配置评选
- [ ] A/B 结论按严格判据表述（TIE 不写成胜）
- [ ] `launch.command` == `launch.groups` 拼装结果 == `.bat` / `.ps1` / `.sh` 实际命令
- [ ] 报告、`.bat`、`.ps1`、`.sh` 四处 `-t/-tb/-b/-ub/-ctk/-ctv/--spec-*` 完全一致
- [ ] 原启动脚本未被修改；报告写明回滚方式
- [ ] 报告渲染校验：章节数、SVG 图表数、无 `None` / `未覆盖` / `0.00 t/s` 占位残留

---

## 6. 本次标定数据（RTX 4060 Ti 16G + 9B Q8_0 dense，量级参考）

| 量 | 值 |
|---|---|
| 标称带宽 / 权重体积 / 理论上限 | 288 GB/s ÷ 9.79 GB ≈ 29.4 t/s |
| 无投机实测 / 反推等效带宽 / 达成率 | 28.9 t/s → 283 GB/s → **98%**（参数层已贴墙） |
| 全量 GPU 卸载 | `-ngl 0→99` 断崖式提升；`-nkvo 1` 把 KV 赶回 CPU 立刻掉速 |
| 唯一大杠杆 | `--spec-type draft-mtp --spec-draft-n-max 2`：同批次 27.78 → **48.30 t/s（+73.9%，accept 0.511）** |
| `n-max` 形状 | n1 40.40 / **n2 48.30** / n3 46.41 / n4 45.33 / n5 42.59 / n6 37.19，过大因接受率衰减反而变慢 |
| 其余轴 | batch / KV / 线程 / 加载 / 亲和 / poll 多数 <1~3% 噪声 |
| MoE 分支 | 35B-A3B：`-ncmoe` 0→16 单调 97.79 → 62.43 t/s（装得下显存时纯负担） |
| 产物规模 | bench 47 阶段 + 补充 6 阶段 + 服务级 41 档 + 覆盖矩阵 37 项 → 报告 22 章 / 20 表 / 17 图 |

> 这些数字是**量级标定**，不是通用结论。换卡 / 换模型 / 换量化档必须重测。
