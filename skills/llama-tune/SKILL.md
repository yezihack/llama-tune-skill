---
name: llama-tune
description: Systematically tune llama.cpp / llama-server inference performance across the full parameter surface (GPU offload -ngl/-mg/-sm/-ts, KV -c/-ctk/-ctv/-np, batch -b/-ub, CPU -t/-tb/-C/-Cr/--numa/--poll, load -lm/--no-warmup, kernel --repack/-lzm/-nopo, auto-fit --fit, speculative --spec-*). Probes max usable -c from GGUF context_length + near-full server prompts, uses best_ctx. Sweeps one axis with llama bench, then iterative coordinate-descent combination search; gates axes by hardware/build, verifies with fixed-seed server measurements, resolves close calls with alternating A/B, emits a tuned launch command plus HTML report. Handles MoE via -ncmoe (VMM overflow trap, expert allocation). Accepts model dir or .gguf; Windows/Linux/macOS, auto-installs llama if missing. Use when asked to speed up / 提速 / 调优 / 优化 local GGUF inference, 探测最大上下文 / 最优上下文, test all performance parameters, find best -ub -b -ngl -ncmoe -fa -ctk/-ctv -t values, tune a MoE model, or produce a tuned llama-server command with benchmark report.
---

# llama.cpp 参数调优

把"逐个参数用不同值测、取最优"做成可复现的流程。核心不是跑一遍 bench，
而是**先算天花板、再分清瓶颈、最后用交替 A/B 抵抗噪声**——否则很容易得出
跨批次漂移造成的假结论。

脚本均在本技能目录的 `scripts/` 下，只依赖 Python 标准库，无需安装依赖。

## 环境：Windows / Linux / macOS 通用

所有脚本经 `scripts/llama_env.py` 解析可执行文件，统一规则：

| 系统 | 统一 CLI（推荐） | 独立二进制（也支持） |
|---|---|---|
| Windows | `llama.exe` | `llama-bench.exe` / `llama-server.exe` |
| Linux / macOS | `llama` | `llama-bench` / `llama-server` |

- `--exe` / config 里的 `exe_*` / plan 里的 `exe` 可以写统一 CLI 名，也可以写绝对
  路径；带不带 `.exe` 都能识别。脚本会自动补 `bench` / `server` 子命令。
- **检测不到 llama 时自动安装**（每个脚本首次调用时触发一次）：

  ```bash
  # Linux / macOS
  curl -LsSf https://llama.app/install.sh | sh
  ```

  ```powershell
  # Windows PowerShell
  irm https://llama.app/install.ps1 | iex
  ```

  安装后 `~/.local/bin` 会加入当前进程 PATH；若自动安装失败，手动执行上面命令即可。

## 铁律（违反会得出错误结论）

1. **先算天花板**：`生成上限 = 显存带宽 ÷ 权重字节数`。实测达成率 > 95% 时，
   调 `-ub/-b/-t/-c` 都不会有超过 5% 的收益，必须换杠杆（量化权重、量化 KV、投机解码）。
2. **只比同批次**：桌面 GPU 跨批次漂移可达 10%，比大多数真实差异都大。
   两个不同时段测的数字**不可比**。
3. **一次只动一个轴**；多轴交叉只为看交互，不为同时定值。
4. **bench 不支持投机解码**。任何 `--spec-*` 必须用服务级实测。
5. **3% 以下当噪声**；3~5% 要交替 A/B 复现两轮；> 5% 才可直接采用。
6. **只跑一个实例**。第二个实例会把第一个的显存驱逐到共享内存（Windows 上
   尤其明显），双方都不报错、只是都变慢，数字全部作废。
7. **采样参数不进调优清单**：`--temp` / `--top-p` / `--top-k` / `--seed` 只改输出内容，
   不改推理吞吐；`seed` 只用于让服务级测量可复现。
8. **显存约束优先于纯速度判定**：KV 精度、量化档位常常在速度上是噪声（<3%），
   但决定 `-c` 能否与权重、mmproj 共存。速度打平时按显存/稳定性取值，
   并在报告里写明这是约束驱动而非速度驱动。
9. **上下文按探测结果取，不写死 32K**：GGUF `context_length` 是硬上限，显存/KV
   精度决定可用上限。先探测 `max_ctx`/`best_ctx` 再定 `-c`；固定 32K 会同时
   漏掉 128K 模型的可用长度和 8K 模型的失败档。

## 流程

### 0. 探测环境

输入可以是**目录或单个 gguf 文件**：给目录时 `inspect_model.py` 自动选最大的
gguf（多量化档位目录里最大的一般是最完整的）。所有脚本的 `--model` / `--input`
都接受两种写法。

```bash
nvidia-smi --query-gpu=name,memory.total,clocks.mem --format=csv
llama --version                    # Windows 用 llama.exe
python scripts/inspect_model.py <model.gguf 或模型目录>
```

`clocks.mem × 2 × 位宽/8 ÷ 1000` = 带宽 GB/s（128-bit GDDR6 @8750MHz → 280）。
`inspect_model.py` 直接给出 KV 每 token 大小、32K 占用、**是否 MoE（expert_count）、
以及模型是否带 nextn(MTP) 头**。MoE 模型先跳到「MoE 调优分支」。
找不到 exe 时先 `which llama`（Windows 用 `where llama`），或查 `~/.local/bin`、
`C:\llama.cpp\build\bin`；脚本检测到缺失会自动安装，见「环境」一节。

**先探构建再排计划**：不同 build 的参数集合不一样，别照抄网上模板。

```bash
llama bench --help | grep -iE "load-mode|mul-mat-q|mmap-threshold|no-warmup|fit|poll|cpu-mask"
llama server --help | grep -iE "threads-batch|parallel|fit|spec-type|cpu-range"
python scripts/iterative_tune.py --plan plan.json --out-dir results/   # 内置 probe 阶段
```

用 `--n-gpu-layers` / `-sm` 之类做一次 `type: "probe"` 单调用，把「本构建是否接受」
记进结果表。实测 b12065 已删除 `--mlock`、`--no-mmap`、`--mul-mat-q`、
`--mmap-threshold`，统一为 `--load-mode`；`--spec-*` 只在 server 侧存在。

🔴 CHECKPOINT：先写下环境摘要（GPU/带宽、CPU 核数、build 版本、模型架构与体积、
是否 MoE）再继续。天花板公式、N/A 轴判定和 MoE 分支入口都依赖它；缺任一项则回到本步补齐。

### 0b. 上下文上限探测（服务级测量之前）

`inspect_model.py` 现在会输出 `model max ctx`（GGUF 硬上限）与按 KV 精度/显存
预算算出的理论 `cap`。理论值只是初筛，必须再用真实服务验证：

```bash
python scripts/inspect_model.py <model.gguf 或目录> --parallel 1   # 读 model max ctx / KV cap
python scripts/serve_bench.py --exe llama --model <model.gguf 或目录> \
  --base "-ngl 999 -fa on -np 1 -t 8 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 --jinja" \
  --probe-context --ctx-max <model max ctx> --ctx-min 4096 --ctx-align 1024 \
  --ctx-headroom 64 --vram-limit-mib <可选：显存上限> \
  --out ctx-trials.jsonl --ctx-out ctx-probe.json
```

探测逻辑：每档真实起一个 server，用 `/tokenize` 造接近 `-c` 的 prompt，发
`n_predict=32` 的完整请求；记录 `/props` 上报的 `n_ctx`、实测 `prompt_tokens`、
`tg` / `pp` / `vram_mib`。二分找最大通过档 `max_ctx`，再在 3% 吞吐阈值与
90% 显存余量内取最大档 `best_ctx`。交付 `-c` 用 `best_ctx`；用户明确要求
「绝对最长」时才用 `max_ctx`。

后续所有服务级阶段必须接上同一个值，否则 KV/显存口径会漂移：

```bash
python scripts/server_stages.py --config config.json --stages server-stages.json \
  --ctx-probe ctx-probe.json --out server-results.jsonl --logdir server-logs/
```

`config.json` 的 `final.c` 设为 `"auto"`，`build_report_spec.py` 会自动采用
`ctx-probe.json` 的 `best_ctx` 并在报告里生成上下文探测表。显式给数字则覆盖 auto。

🔴 CHECKPOINT：记录 `model max ctx` / `max_ctx` / `best_ctx` / `prompt_tokens` /
`vram_mib` 五项；`best_ctx` 未定不得进入第 3 步服务级实测。探测全失败时先降
KV 精度或加 `--vram-limit-mib`，不要用未经验证的 `-c` 硬跑。

### 1. 算天花板，决定要不要调

权重字节数取 GGUF 文件大小。先用 `serve_bench.py` 测一个基线，拿 `tg_avg` 和上限比：

- 达成率 > 95% → 已经贴墙，**跳到第 3 步找大杠杆**，不要浪费在第 2 步。
- 达成率 < 90% → 有参数层面的空间，继续第 2 步。
- **MoE 模型例外**：模型装不下显存时，分母不是文件体积而是"显存装得下的
  激活权重"，天花板公式失真——此时直接走 MoE 分支（专家分配远大于
  其他轴的收益，先 M0 查溢出、再 M1 扫 ncmoe，然后才回到本流程）。

反推达成率别拍脑袋假设利用率，直接从实测算：

```
等效带宽 (GB/s) = 实测 tg (t/s) × 权重体积 (GB)
达成率 = 等效带宽 ÷ 标称带宽
标称带宽 = 显存速率(Gbps) × 位宽(bit) ÷ 8      # 4060 Ti: 18 × 128 ÷ 8 = 288
```

实例：9B Q8_0 权重 9.79 GB、实测 28.9 t/s → 283 GB/s，达成率 98%。
此时**不要再做逐轴 sweep**，直接找投机解码 / 更低的量化档 / 换卡。
反过来，小模型 Q4 的达成率会明显更低（kernel launch、调度、KV 访问占比
变大），所以不要拿 0.55 之类的固定"有效带宽系数"套所有模型——按上式实测反推。

### 2. bench 单轴扫描

```bash
python scripts/sweep.py --exe llama --model m.gguf \
  --base "-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 4096" \
  --axes "ub=256,512,768,1024,1536" --p 4096 --n 0 --r 3
```

输出：排名表 + 最优组合 + 每个值的边际均值 + 自动判定（NOISE / WEAK / REAL）。
按这个顺序扫：

| 序 | 轴 | 指标 | 注意 |
|---|---|---|---|
| 1 | `-ub` | pp（`--n 0`） | `--p` 必须 ≥ 最大 ub，否则测的是被 `-p` 截断的 ub |
| 2 | `-b` | pp | 与 ub 交叉，看交互 |
| 3 | `-ctk/-ctv` | pp + tg（`--n 128`） | 两者都要看 |
| 4 | `-fa` | tg | 用 f16 KV 对比，否则组合无效 |
| 5 | `-t` | tg | 只为确认无影响，不要深挖 |
| 6 | `-d 0,4096,8192,16384,32768` | 两者 | 决定长上下文场景的预期 |

上表是**最小必要集**。用户要求「尽可能都测到」时按完整六类清单扫，
见 `references/parameter-map.md` 的覆盖矩阵；`sweep.py` 现已内置全部轴：

| 类别 | 可扫轴（`--axes` 键） |
|---|---|
| GPU 卸载 / 多卡 | `ngl` `sm` `mg` `ts` `dev` `nkvo` |
| 上下文 / KV | `ctk` `ctv` `fa` `d`（`-c` 只在 server 侧） |
| Batch | `b` `ub` |
| CPU 线程 / 亲和 | `t` `poll` `C` `cpu_strict`（`tb` `Cr` 只在 server 侧） |
| 加载 / 内存映射 | `load` `lzm` `repack` `nopo` `no_host` `embd` |
| 进程级 / 自动适配 | `numa` `prio` `no_warmup` `fitt` `fitc` → 必须走 `global` 阶段 |

`--poll` / `-C` / `--cpu-strict` 在 bench 里属于 test parameters，可在**一次调用内**
逗号扫描；`--numa` / `--no-warmup` / `--prio` / `-fitt` / `-fitc` 是进程选项，
一次进程只能取一个值，必须用交替调用对比（下面 `global` 阶段）。

### 2b. 迭代组合搜索（不是"测一个基线再比")

用户要「不断组合、得出最佳参数组合」时用坐标下降，而不是把每个轴都拿去和同一个
基线比。每一步都从**当前最优配置**出发，扫一个轴、采纳胜者、再扫下一个轴，
跑两遍以捕捉交互（`-ub` 随 `-b` 漂移、`-fa` 门控量化 V）：

```bash
python scripts/iterative_tune.py --plan plan.json --out-dir results/
```

plan 里每阶段可指定 `axis` / `values` / `pick`(pp|tg) / `p` / `n` / `r` /
`min_gain` / `set`（临时固定其他轴，避免 `-fa off` + 量化 V 这类无效组合）/
`skip_if_noise`（第二遍自动跳过第一遍判为 NOISE 的轴）。三类阶段：

| 类型 | 用途 | 抗漂移手段 |
|---|---|---|
| `sweep` | 一次 bench 进程内逗号扫描 | 同批次，天然可比 |
| `global` | 进程选项，每值一个进程 | `rounds` 轮 A B / B A 交替 |
| `probe` | 构建/设备是否接受某参数 | 记录 returncode 与错误文本 |

采纳规则：`spread < 3%` → 保持现值；`≥3%` 再要求相对现值增益 ≥ `min_gain`(默认3%)。
这样搜索不会为了 1% 抖动反复改配置。产物 `stages.jsonl`（每轴每档均值与判定）
+ `summary.json`（最终组合）。

**交付前必做的组合合法性闸**（坐标下降只保证「单轴最优」，不保证组合合法）：

1. `-ub ≤ -b`；bench 允许 `-ub > -b` 且不报错，服务级会被 `min(b, ub)` 截断。
2. 单卡 `-mg 0`、dense 模型不带 `-ncmoe` / `-ot`；把 probe 判为 N/A 的轴从
   `final_base` 剔除，而不是留着"反正没影响"。
3. 检查各轴绝对基线是否随阶段号整体漂移（外进程抢显存会让第一遍数字系统性偏低）。
   有漂移就在干净条件下生成补充计划重跑，用 `results-supplement/stages.jsonl`
   覆盖被污染的轴结论。
4. batch / KV 精度 / 上下文 / `-tb` / `-np` 的最终值以**服务级固定种子实测**为准，
   bench 结论只作初筛——尤其 KV 精度速度是噪声时，按显存预算而非 t/s 取值。

参考实现：本次调优目录下的 `make_supplement.py` 会读 `summary.json`、强制修回非法
`-mg`、把失败轴排进重跑计划；`build_report.py` 从所有 JSONL 反推报告数字，
不让结论与原始数据脱节。

### 2c. 适用性闸门（先判 N/A，再决定要不要测）

| 条件 | 不适用轴 | 处理 |
|---|---|---|
| 单卡 | `-mg` `-sm row` `-ts` `-sm tensor` | 只做 probe 记录「不适用/无收益」，**不进采纳流程**；`-sm none/layer` 仍可扫（实测 tg 差 0.0%） |
| dense 模型 | `-ncmoe` `-ot ".exps.=CPU"` | 记为 MoE-only，不进结论表 |
| bench | `-tb` `-np` `-c` `-Cr` `--spec-*` `--fit` | 放到服务级验证 |
| 模型完全装得下显存 | `--fit` / `-fitt` | 只影响自动决策，不改变稳态吞吐 |
| 采样参数 | `--temp` `--top-p` `--top-k` | 不列入性能轴 |

### 2d. 全流程实测编排（"尽可能都测到 + 不断组合 + 报告"）

用户要的不是快速调一两个值，而是「技能升级 + 全参数实测 + 报告」时，按
`references/full-tune-playbook.md` 走**工程化模式**：把测试组织成独立工作目录，
所有中间产物落 JSONL，报告数字一律从 JSONL 反推。八阶段固定顺序：

| 阶段 | 做什么 | 编排脚本 / 产物 |
|---|---|---|
| S0 | 独占 GPU 预检 + 环境/构建探测 | `inspect_model.py` → 环境摘要 |
| S1 | 列覆盖矩阵（验收表）+ 参数探针 | `COVERAGE` + `iterative_tune.py` 的 `probe` 阶段 |
| S2 | bench 坐标下降主扫描 `passes=2` | `scripts/iterative_tune.py --plan plan.json --out-dir results/` |
| S3 | 污染轴重跑 + 非法 flag 强制修回 | `scripts/make_supplement.py` → `results-supplement/` |
| S4 | MoE 分支补测（dense 主模型时） | `plan-moe.json` → `results-moe/` |
| S5 | 服务级固定种子多档验证 | `scripts/server_stages.py --config config.json --stages server-stages.json` |
| S6 | 3–8% 候选自动交替 A/B | `scripts/run_ab.py` → `ab-result.txt` / `ab-runs.json` |
| S7 | 汇总 → 报告 → 同源启动脚本 → 验收 | `scripts/build_report_spec.py` → `make_report.py` + `make_launchers.py` |

`templates/` 下有可直接复制改路径的 `config.json` / `plan-full.json` /
`server-stages.json` / `report-spec.skeleton.json`。所有编排脚本通过 `--config`
读路径，不硬编码模型。

**四条工程契约**（比方法论更容易被忽略）：

1. **JSONL 是唯一事实源**：`stages.jsonl` / `server-results.jsonl` / `summary.json`
   是报告的唯一输入，禁止手写测量值；`build_report_spec.py` 骨架已内置覆盖矩阵状态
   推导与合法性闸。
2. **干净的 `final_base` 优先**：主扫描的 `summary.json` 可能带误采纳的非法值，
   交付一律取 `results-supplement/summary.json`。
3. **同源交付**：`report-spec.json` 的 `launch` 块同时喂给报告正文、`.bat`（`^`
   续行）、`.ps1`（反引号续行）与 `.sh`（反斜杠续行），四者命令逐字一致，
   不会各写一份然后漂移。
4. **验收清单**：playbook 第 5 节 13 条逐条打勾，其中硬指标是
   「覆盖矩阵 `未覆盖 == 0`」「A/B 的 TIE 不写成胜」「报告无 `None` / `0.00 t/s`
   占位残留」「原启动脚本未改动、写明回滚」。

🛑 STOP：进入服务级实测前，必须确认 S0–S2 产物齐全、`-ub ≤ -b` 等组合合法性闸通过、
且未把 probe 判为 N/A 的轴留在 `final_base`。任一项不满足则先修 plan 重跑，不得带病进入 S5。

## MoE 调优分支（expert_count > 0 时，这步排在一切轴之前）

MoE 模型的总参数远大于激活参数（如 35B-A3B：256 专家激活 8 个）。生成时每个 token
只读激活专家的权重，所以**瓶颈不在"总参数 × 显存带宽"，而在"激活专家能否都在
显存里"**——这产生了 dense 模型没有的第一杠杆：专家分配。

### M0. 先查隐性溢出陷阱（MoE 最大的坑）

模型体积 > 显存时，直接 `-ngl 99` **不会报错**：CUDA VMM 会把装不下的权重
悄悄溢出到系统内存，走 PCIe 每次取专家权重。表面"跑起来了"，实际 tg 崩到
接近纯 CPU 水平（实测 21GB 模型塞 16GB 卡：全塞 10.95 t/s vs 纯 CPU 9.5 t/s）。

判定方法：**tg 掉到纯 CPU 基线附近且无任何警告 = 溢出**。先测 `-ngl 0` 拿纯 CPU
基线，再测全卸载，两者接近就确认中招。注意桌面上多开的 GPU 程序也算进
"已用显存"，挤占后同样触发溢出。

### M1. `-ncmoe N` 扫描：把前 N 层的专家留在内存

**先判前提**：只有 M0 确认发生隐性溢出时，这个轴才有收益。模型本来就装得下
显存时 `-ncmoe` 是纯负担——4060 Ti + 35B-A3B Q3_K（13.3 GiB）实测
`0→97.79 / 4→86.70 / 8→78.65 / 12→69.58 / 16→62.43 t/s`，
pp 从 2805 掉到 535，单调下滑。别把「MoE 模型」和「需要 ncmoe」划等号。

`-ncmoe N` 把前 N 层的 MoE 专家权重留在 CPU 内存，其余全部进显存。曲线形状
固定：**N 太小 → 显存仍溢出，tg 崩到 15~19；N 贴着显存上限 → 峰值；N 再大 →
留在内存的专家变多，缓慢线性下滑**。所以峰值 = 贴线位置，扫法：

```bash
python scripts/sweep.py --exe llama --model <dir-or-gguf> \
  --base "-ngl 99" --axes "ncmoe=8,10,12,14,16,18,22" --p 512 --n 128 --r 2
```

- 先粗扫定位崩塌区与下滑区，再在峰值附近加密。
- **上下文越大峰值 N 越大**：KV cache 挤占显存。经验：KV f16 每多 16K 上下文
  约 +2（本例 32K 拐点从短上下文的 12 移到 14）。换上下文必须重扫。
- 用 `serve_bench.py` 在真实 `-c` 下复核拐点——bench 默认上下文短，
  拐点会偏小。

### M2. 备选方案对照（都试过，结论如下）

| 方案 | 实测结论 |
|---|---|
| `-ot ".exps.=CPU"`（全部专家进内存） | 能用但劣于 ncmoe 分割（35.5 vs 59.2 t/s），ncmoe 能把"够得着"的专家放进显存 |
| `-cmoe`（评论区流行写法） | 全部专家进共享内存，弱于 -ncmoe（UP 主 38 t/s vs 本机 55 t/s） |
| KV q8_0 + `-fa` | **显存不是瓶颈时反而降速**（59.2 → 43.7）；只在 KV 挤占专家显存时考虑 |
| `--load-mode mlock` | 不提速（三模式打平），只在内存紧张时防交换 |

### M3. 交付命令形状

```bash
llama server -m <model.gguf> -ngl 99 -ncmoe <峰值N> -c <目标上下文> --load-mode none
```

`--load-mode` 是新版的统一入口：`none`=旧 `--no-mmap`、`mlock`、`mmap+mlock`。
老版传 `--mlock` 会直接报 invalid argument。

### 3. 服务级验证（投机解码必须走这一步）

bench 测不到投机、mmproj、HTTP 开销。把候选配置放进真实服务再测：

```bash
python scripts/serve_bench.py --exe llama --model m.gguf --mmproj mmproj.gguf \
  --base "-fa on -ngl 999 --jinja -c 32768 -np 1 -t 6 -tb 6 --cache-type-k q8_0 --cache-type-v q8_0" \
  --extra "--spec-type draft-mtp --spec-draft-n-max 2" \
  --label mtp-n2 --rounds 3
```

返回 `tg_en / tg_zh / tg_avg / tg_min / pp / vram_mib / accept`。
`accept` 是投机接受率，用它解释 `n-max` 为什么在某处拐弯。

投机扫描顺序：先确认 `--spec-type` 有无收益（通常 +50% 以上），再扫 `n-max` 1..5
（通常 2~3 最优）。**不要碰 `--spec-draft-p-min` 和 `--spec-draft-n-ubatch`**，实测都变差。

**只有 server 侧能测的轴**（bench 无对应参数，统一用 `serve_bench.measure()`
换 `--extra` 字符串逐档跑）：

| 轴 | 扫法 | 关注 |
|---|---|---|
| `-tb` 批处理线程 | 4/6/10/14 | 与 `-t` 独立，全 GPU 卸载时通常是噪声 |
| `-np` 并发 slot | 1/2/4 | 固定 `-c` 时每 slot 分到的 ctx 变小；看总吞吐而非单请求 tg |
| `-c` 上下文 | 8192/16384/32768/65536 | 与 `vram_mib` 一起看，别只比 t/s |
| `-Cr` / `-Cb` / `--cpu-strict-batch` | 核范围 / 批处理亲和 | 与 `-C` 同理，超物理核数会掉速 |
| `--fit` / `-fitt` / `-fitc` | on/off | 自动算 ngl/ctx，模型装得下时不改变稳态 |
| `--no-warmup` | on/off | 只影响启动与首请求，稳态无差 |
| `--load-mode` / `--no-mmap` / `--mlock` | 各模式 | 新版统一 `-lm`；mlock 是防交换不是提速 |
| `-ctkd` / `-ctvd` | 草稿 KV 精度 | 投机模型的显存细调 |

服务级每档建议 `rounds=2`、`n_predict` 取 128~256：单档约 30~45 秒，
20 档仍在 15 分钟内。差值 3~8% 的候选一律再进第 4 步交替 A/B。

### 4. 交替 A/B 定论

两个候选差 3~8% 时（常见于预填充曲线上重合、只有生成分得出来），跑：

```bash
python scripts/ab_test.py --exe llama --model m.gguf \
  --base "..." --a "-ub 512" --b "-ub 768" --rounds 2
```

交替执行 A B A B 并逐对比较，抵消漂移。判定规则：全部同向且均值 ≥3% → 采用；
同向但 <3% → TIE，选显存/启动开销更小的；方向翻转 → NOISE，不要动。

🔴 CHECKPOINT：判 TIE 时按「更省 / 更稳」取值并在报告写明「方向一致但未过 3% 阈值」，
禁止把 TIE 写成胜者；判 NOISE 则保留原配置，不进交付命令。

### 5. 交付

产出六样：

1. 完整启动命令（Windows `.bat` / `.ps1` + Linux/macOS `.sh`，由同一 `launch` 块生成）
2. 扫描结果表（每档均值 + 判定；截断轴要标注"非零基"）
3. **参数覆盖矩阵**：六类参数逐个标注「实测 / 不适用 / 构建不支持 / 仅服务级」，
   以及每个轴的判定（REAL / WEAK / NOISE），这是"是否都测到了"的验收依据
4. 原命令备份与回滚方式
5. 适用边界：什么场景该改哪个值（如长文档 RAG 要降 `-c` 而不是加）
6. **统一 HTML 报告**（`scripts/make_report.py`，所有模型共用一套模板）：

```bash
python scripts/make_report.py --spec report.json \
  --input <目录或gguf> --out report.html
```

`--input` 给目录或文件时会直接读 GGUF 头自动填模型元数据（文件名、体积、
架构、层数、专家数），保证报告里的模型信息与实测文件一致。spec 的完整
schema 用 `python scripts/make_report.py --spec-example` 查看。

**图表自动生成**（纯 SVG，无外部依赖）：凡数据表里含生成速度列的章节，
模板自动在其上方渲染横向条形图——差距大小一眼可读（三根等高的柱子本身
就是"打平"的结论）；`ncmoe`/`ngl` 扫描自动渲染折线图，支持多系列（如
短上下文 vs 32K 两条曲线看拐点右移）、双轴（tg 线性 + pp 对数）、区间底色
（VMM 溢出区红底 / 下滑区琥珀底）与峰值高亮点。spec 里 `series` 提供曲线
数据、`zones` 提供区间，缺省时从 `rows` 自动推导单系列。图表之下保留
精确数字表，两者互补。

## 常见陷阱

### 参数与场景

- **`-ngl` 不是连续量**：任意一层留在 CPU，该层权重每 token 过 PCIe 一次。
  显存不足时按 `-c` → KV 精度 → 更小量化 → 最后 `-ngl` 的顺序降。
- **量化 V 必须开 `-fa`**，否则启动失败。测 KV 精度时关 fa 得到的是无效组合。
- **`-fa` 的主要收益是显存，不是速度**：4060 Ti + 9B Q8_0 + f16 KV @32K 服务级实测，
  `-fa off` 峰值 15829 MiB（几乎顶满 16G），`-fa on` 降到 11691 MiB，省 4.1 GiB；
  pp 同时 3196→3426（+7%），但 tg 只差 0.11 t/s。别因为「生成没变快」就关掉它。
- **`-ub` 最优值随 `-b` 漂移**：先定 b 再定 ub。
- **`-ub` 超过 1024 通常掉速**：计算缓冲挤占显存 + wave 尾部不满。
- **预填充与生成衰减方向相反**：32K 深度 pp −45%、tg −14%。长文档场景别为了 tg 加 `-c`。
- **MTP 需要模型自带 nextn 头**：`inspect_model.py` 会告诉你有没有。没有就改用
  `ngram-simple` 或挂独立 draft 模型，收益小得多。
- **别信"某个线程数最优"**：两轮测试排序会对调，纯噪声。
- **bench 的 `--p` 小于 ub 时结论无效**：ub 被 `-p` 截断，看起来"大 ub 更慢"。
- **A/B 结论只对当次条件成立**：上下文长度、KV 精度、量化档位任一改变都要重测。
  实例：同一组 `-ub 512/768` 在 `-c 32768` 下差 8%，在 `-c 8192` 下是平手。
- **模型 > 显存时全卸载不报错、只变慢**（MoE 陷阱之首）：tg 掉到纯 CPU 水平
  就是 CUDA VMM 隐性溢出，先测 `-ngl 0` 基线对照，再用 `-ncmoe` 分配专家。
- **`-ncmoe` 的最优值随 `-c` 漂移**：KV cache 挤占显存，经验上 KV f16 每 +16K
  上下文 N 约 +2。换上下文必须重扫，bench 短上下文的拐点偏小。
- **MoE 模型 KV q8_0 + fa 不是免费午餐**：显存富余时反而降速（实测 −26%），
  只有 KV 挤占专家显存时才值得开。
- **`-ngl 99` 对 MoE 仍是对的**：先全卸载再让 `-ncmoe` 拉专家回内存，
  而不是降低 ngl 把整层（注意力+专家）都留在 CPU——前者只牺牲专家读取，
  后者连注意力一起牺牲。

### 测量与判定

- **base 里已带被扫的同一标志**：会给 bench 传两次同一 flag，输出异常甚至没有行。
  `sweep.py` 现在会先剥离被扫标志；自己拼命令时也要检查。
- **pp 与 tg 不能混在一张排名表里**：3000 t/s 的 pp 行会永远压过 30 t/s 的 tg 行。
  必须按 metric 分组后分别算边际均值。
- **JSONL 字段名有前缀**：`n_threads` / `n_ubatch` / `n_gpu_layers`，不是
  `threads` / `ubatch`。用 `-o jsonl` 解析时按字段映射表取。
- **单卡上 `-mg 1` 是「误采纳毒药」**：本机构建里单独扫 `-mg 0,1` 两档都在噪声内
  （0.0%），但坐标下降搜索曾用一次跨批次漂移（+6.6%）把 `1` 采纳进组合。此后
  所有携带该组合的阶段都带 `-mg 1`，扫 `-sm` 时直接整批失败：
  `invalid value for main_gpu: 1 (available devices: 1)`。**迭代搜索里一个误采纳
  会毒化后续全部阶段**，所以对「已知 N/A 轴」不要放进采纳流程，probe 记录即可；
  pass2 出现整批 ERROR 时先查 base 里有没有上一遍误采纳的非法值。
- **`-ub > -b` 是伪最优**：两个轴分别按 pp 独立扫，可能得出 `-b 1024 -ub 2048`
  这类物理上无意义的组合（ubatch 本应 ≤ batch）。bench 不报错，但服务级会按
  `min(b, ub)` 截断。**交付前必须做一次组合合法性检查**：`-ub ≤ -b`、`-ngl ≤ 层数`、
  单卡 `-mg 0`、`-np × ctx` 不超预算；并用服务级 A/B 复核 batch 对。
- **跨批次整体漂移会伪装成 REAL 增益**：外显存被别的进程占用时，早期轴的 tg 全在
  22~25 t/s，服务关闭后同配置变成 29.8 t/s。同一遍里「越往后越快」的整体抬升
  不是参数收益。判据：看每轴 pp/tg 的**绝对基线**是否随阶段号单调漂移；发现后
  宁可整遍重跑，也不要保留第一遍的采纳值。
- **单卡 `-sm` 各值表现不一致**：`row` 直接报
  "device CUDA0 does not support split buffers"；但 `tensor` 与 `-ts 0.7,0.3`
  的探针是 `ok=True`（构建接受、只是没有第二张卡可切），`none`/`layer` 的
  tg 差 0.0%。探针出现部分行时不能拿这些行算边际均值；结论要写成
  「row 不支持 / 其余单卡无收益」，不要笼统写「row/tensor 都报错」。
- **固定种子 + 重复 prompt 会喂出假投机收益**：`serve_bench` 每轮用同一个
  seed 和同一段 prompt，`ngram-cache` 类投机因此命中率虚高（本机实测
  39.30 t/s / accept 0.201，看起来像 +41%）。这类收益依赖输入重复度，**不能
  外推到真实对话**。评选「最佳配置」时把 `ngram-cache` 从候选中剔除，只保留
  表里展示；模型自带 nextn 头时优先 `--spec-type draft-mtp`。
- **算增益必须用同批次对照，不要用早先的独立基线**：本机服务级第 28 档起
  桌面 GPU 出现约 6% 的整体漂移，早批次基线 29.68 t/s、同批次 `spec-none`
  只有 27.78 t/s。若拿早基线算，MTP 增益会被少报/口径不一。给每个增益
  实验配一个紧邻的对照组（`--spec-type none`），并在报告里同时列出
  「同批次对照」与「独立基线（仅作 sanity check）」。
- **3–8% 的接近差距要交替 A/B 定论，且允许判 TIE**：`draft-mtp n2` 与 `n3` 只差
  4.1%，落在该区间。两批 A B / B A 复现（共 4 对）方向全由 n2 领先，但
  批次1 n2 41.64 vs n3 40.22（-3.4%）、批次2 38.48 vs 37.59（-2.3%，低于 3%
  判据）→ **严格判定是 TIE**，按「方向一致 + 更省 draft token / 更低显存」取 n2。
  排序不能只靠一次扫描，尤其 spec 类参数波动大；报告里不要把一个 TIE 写成大胜。
- **服务级与 A/B 的绝对 t/s 可能不可比**：`server_stages.py` 常用 `n_predict=96`，
  而 `ab_test.py` 走 `serve_bench.measure()` 默认 `n_predict=300`，长生成均值更低。
  本次 spec 表 48.30 t/s、A/B 里只有 38.48 t/s，属口径差异而非回退。只有**同批次内
  的 A/B 差值**有意义，必须写进报告页脚。

## References

- `references/parameter-map.md` — 全参数覆盖矩阵：物理量、幅度、测试层级、
  CLI ↔ llama-cpp-python 别名、扫描顺序、判据
- `references/full-tune-playbook.md` — **全流程实测 SOP**：8 阶段编排、目录与产物
  契约、`config.json` / `server-stages.json` schema、口径纪律、13 条验收清单、
  4060 Ti + 9B Q8_0 标定数据
- `references/case-ornith-9b.md` — 4060 Ti + 9B Q8_0 的完整实测数据，作为量级标定
- `references/moe-tuning.md` — MoE 专家分配方法论 + 21GB Q6_K MoE 在 16GB 卡上的
  完整实测（ncmoe 曲线、32K 拐点、mlock、评论区情报核对），MoE 案例标定
- `scripts/iterative_tune.py` — 坐标下降式迭代组合搜索（sweep / global / probe 三类阶段）
- `scripts/sweep.py` — 单轴扫描，结构化 JSONL 解析 + pp/tg 分指标判定
- `scripts/serve_bench.py` — 服务级固定种子测量 + `--probe-context` 满上下文探测
  （`/props` 上报 n_ctx、`/tokenize` 造近满 prompt、`max_ctx`/`best_ctx`、显存峰值）
- `scripts/ab_test.py` — 交替 A B / B A 定论（3% 判据、TIE / NOISE 判定）
- `scripts/server_stages.py` — 服务级多档驱动，读 `config.json` + 档位清单，逐档起停服务；
  `--ctx-probe` / `--force-ctx` 把所有阶段强制到探测出的 `-c`
- `scripts/make_supplement.py` — 强制修回非法 flag + 生成污染轴重跑计划（含 MoE 计划）
- `scripts/run_ab.py` — 从服务级结果自动挑 top2、按 3–8% 触发交替 A/B
- `scripts/build_report_spec.py` — 报告 spec 骨架：覆盖矩阵状态推导、合法性闸、launch 块；
  `final.c=auto` 时采用 `ctx-probe.json` 的 `best_ctx` 并输出上下文探测表
- `scripts/llama_env.py` — 跨平台可执行文件解析（`.exe` 后缀 / 统一 CLI 子命令）+ 缺失时自动安装
- `scripts/make_launchers.py` — 从 `launch` 块同源生成 `.bat` / `.ps1` / `.sh`
- `scripts/make_report.py` — 统一 HTML 报告渲染（纯 SVG 图表，无外部依赖）
- `templates/` — `config.json` / `plan-full.json` / `server-stages.json` /
  `report-spec.skeleton.json`，复制到工作目录改路径即可复跑
