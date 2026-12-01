# 参数与物理量的映射 / 全参数覆盖矩阵

调参前先知道每个参数动的是什么。动错桶，扫一百组也没用。
本文件是「是否都测到了」的验收清单；实跑时配合 `scripts/iterative_tune.py` 的阶段记录。

## 一、先算天花板（决定还要不要调）

```
生成上限 (t/s) = 显存带宽 (GB/s) ÷ 权重字节数 (GB)
```

- 带宽：`nvidia-smi --query-gpu=clocks.mem --format=csv` 拿到 MHz，乘以 `2 × 位宽/8 / 1000`。
  128-bit GDDR6 @ 8750MHz → 8750 × 2 × 16 / 1000 = **280 GB/s**（标称 288，实测偏低）。
- 权重字节数：GGUF 文件大小（Q8_0 的 9.2B 模型约 9.79 GB）。

实测达成率 = 实测 tg ÷ 上限。**达成率 > 95% 说明已经贴墙**，此时调 `-ub`/`-b`/`-t`/`-c`
都不会有超过 5% 的收益，必须换杠杆：量化权重、量化 KV、投机解码。
MoE 装不下显存时公式失真，改走 MoE 分支（`-ncmoe`）。

## 二、三个桶

| 桶 | 参数 | 期望幅度 | 说明 |
|---|---|---|---|
| 影响每 token 搬运字节 | 权重量化、`-ctk/-ctv`、`--spec-*` | 3% ~ 60% | 唯一能真正提高生成速度的桶 |
| 影响预填充 | `-b`、`-ub`、`-fa`、`-c`/`-d` | 3% ~ 45% | 对生成几乎无影响 |
| 只影响调度 / 稳定性 | `-t`、`-tb`、`--poll`、`-np`、亲和、加载模式 | 噪声内 | 不要在这上面花时间 |

## 三、全参数覆盖矩阵

「层级」列：`S` = bench 单轴逗号扫描（同批次）；`G` = 进程选项，需交替调用；
`V` = 只能服务级 `serve_bench`；`P` = 只做能力探针。
「适用」列：单卡 / 多卡 / MoE / 构建相关。

### 1. GPU 卸载（影响最大）

| 参数 | 简写 | 作用的物理量 | 幅度 | 层级 | 适用 |
|---|---|---|---|---|---|
| `--n-gpu-layers` | `-ngl` | 每层落 CPU 就多一次 PCIe 往返，断崖不是百分比 | >80% | S | 全场景；显存不足时最后才降 |
| `--main-gpu` | `-mg` | 多卡时 scratch/KV 放哪张卡 | 多卡 0~10%；单卡 0% | P | 单卡**只做 probe**，不要进采纳流程；误采纳 `1` 会让后续 `-sm` 整批报 `invalid value for main_gpu: 1` |
| `--split-mode` | `-sm` | 多卡切分方式：none / layer / row / tensor | 多卡决定成败 | S/P | 单卡：`row` 报 `does not support split buffers`；`tensor` 探针 ok=True 但无第二张卡可切；`none`/`layer` tg 差 0.0% |
| `--tensor-split` | `-ts` | 多卡权重比例 | 多卡 0~20% | P | 单卡 N/A |
| `--flash-attn` | `-fa` | attention 的 HBM 访问 O(N²)→O(N) | pp +3~8% | S | 新 N 卡优先开；量化 V 必须开 |
| `--no-kv-offload` | `-nkvo` | 把 KV 赶回内存 | −20% 以上 | S | 只用于确认 KV 必须在显存 |
| `--device` | `-dev` | 后端设备选择 | — | S | 多后端/RPC |
| `--override-tensor` | `-ot` | 张量级手动分配 | MoE 大 | P | MoE 专家分配 |
| `--n-cpu-moe` | `-ncmoe` | 前 N 层专家留内存 | MoE 第一杠杆 | S | MoE-only，dense 模型 N/A |

### 2. 上下文 & KV Cache（显存大户）

| 参数 | 简写 | 作用的物理量 | 幅度 | 层级 | 适用 |
|---|---|---|---|---|---|
| `--ctx-size` | `-c` / `n_ctx` | KV 预分配，线性吃显存 | 长文本 pp −45% | V | bench 用 `-d` 模拟深度 |
| `--cache-type-k` | `-ctk` | K 每 token 字节数 | tg +0~3%、显存 −47% | S | 量化 V 必须配 `-fa` |
| `--cache-type-v` | `-ctv` | V 每 token 字节数 | 显存为主，速度常是噪声 | S | q4_0 常不再涨 |
| `--parallel` | `-np` | 并发 slot；固定 `-c` 时每 slot ctx 变小 | 多用户总吞吐 | V | 单用户取 1 |
| `--n-depth` | `-d` | 预填充时的 KV 深度（bench 版 `-c`） | pp −45% / tg −14% @32K | S | 长上下文场景标定 |
| `--kv-unified-per-slot` | — | 共享 KV 池的 per-slot 上限 | — | V | 新版多 slot 细调 |

```
KV/token = 2 × 层数 × KV 头数 × head_dim × 每元素字节
```
32 层 / 4 KV 头 / 256 维 = 65,536 元素 → f16 128 KiB、q8_0 68 KiB、q4_0 36 KiB；
32K 上下文分别 4.0 / 2.12 / 1.12 GiB。**速度打平时按显存取值**（铁律 8）。

#### 2.1 `-c` 的最大可用值怎么定（不要写死 32K）

两层上限，取小者：

1. **模型硬上限**：GGUF `context_length`（`inspect_model.py` 的 `model max ctx`）。
2. **显存/服务上限**：`inspect_model.py ... --parallel N` 给出理论 KV cap；
   再用 `serve_bench.py --probe-context --ctx-max <model max ctx>` 真实起服务、
   用 `/tokenize` 造近满 prompt 发请求，验证 `/props` 的 `n_ctx` 与实测
   `prompt_tokens`。输出 `max_ctx`（最大通过档）和 `best_ctx`（tg 与最优差
   <3%、显存余量达标的最大档）。

交付 `-c` 默认取 `best_ctx`；仅当用户要求绝对最长时取 `max_ctx`。
服务级其他轴也要用 `--ctx-probe ctx-probe.json` 强制到同一个 `-c`，否则
KV 精度/显存结论会与最终命令口径不一致。`config.json` 里 `final.c=auto`
即自动采用探测结果。

### 3. Batch 批处理（预填充）

| 参数 | 简写 | 作用的物理量 | 幅度 | 层级 | 适用 |
|---|---|---|---|---|---|
| `--batch-size` | `-b` / `n_batch` | 逻辑调度队列上限 | pp 5~10%，tg 0 | S | 默认 2048 |
| `--ubatch-size` | `-ub` / `n_ubatch` | 实际单次算子规模 / 计算缓冲 | pp 5~10%，tg 0 | S | 默认 512；>1024 常掉速；最优值随 `-b` 漂移 |

约束：`-ub ≤ -b`，bench 的 `-p` 必须 ≥ 最大 `-ub`，否则测的是被截断的 ub。
**坐标下降独立扫两轴会产出 `-b 1024 -ub 2048` 这类违法组合**（bench 不报错，
服务级按 `min(b, ub)` 截断）。交付前必须强制修回，并用服务级 `bu` 组 A/B 复核
这对参数；差异 <3% 时按预填充更快的一档取值。

### 4. CPU 线程 & 亲和（纯 CPU / 混合卸载）

| 参数 | 简写 | 作用的物理量 | 幅度 | 层级 | 适用 |
|---|---|---|---|---|---|
| `--threads` | `-t` / `n_threads` | decode 阶段 CPU 线程 | 全 GPU 卸载时噪声 | S | 不超过物理核数（14） |
| `--threads-batch` | `-tb` / `n_threads_batch` | prefill 线程 | 噪声 | V | 可略高于 `-t` |
| `--cpu-mask` | `-C` | 线程绑核 hex，减少调度抖动 | 0~3% | S | P 核 / E 核分组可测 |
| `--cpu-range` | `-Cr` | 核范围 `0-7` | 0~3% | V | 与 `-C` 互补 |
| `--cpu-strict` | — | 严格亲和 0/1 | 噪声 | S | 需先有 `-C` 才有意义 |
| `--cpu-mask-batch` / `--cpu-range-batch` / `--cpu-strict-batch` | `-Cb` / `-Crb` | 批处理线程的亲和 | 噪声 | V | 多路服务器 |
| `--numa` | — | NUMA 节点优化 | 单路 0 | G | 多路 AMD/Intel 才有意义 |
| `--poll` | — | 轮询等待 0~100（默认 50） | 0~2% | S / V | 小值降延迟、抬 CPU 占用 |
| `--prio` | — | 进程/线程优先级 −1..3 | 0~2% | G | 只能交替调用对比 |

**两轮 `-t` 排序会完全对调 = 噪声**；唯一确定的是超过物理核数会掉速。取物理核数一半左右够用。

### 5. 模型加载 & 内存映射（启动与稳定性）

| 参数 | 简写 | 作用的物理量 | 幅度 | 层级 | 适用 |
|---|---|---|---|---|---|
| `--load-mode` | `-lm` | auto/none/mmap/mlock/mmap+mlock/dio | 稳态 0% | S / V | 新版统一入口；`none`=旧 `--no-mmap` |
| `--no-mmap` | — | 全读入内存 | 稳态 0% | P | b12065 已删除，报 invalid |
| `--mlock` | — | 锁定内存防 swap | 稳态 0%，防卡顿 | P | b12065 已删除 |
| `--mmap-threshold` | — | 小模型直接读入阈值 | 启动 | P | 部分构建才有 |
| `--no-warmup` | — | 跳过预热 | 首 token 不稳，稳态 0% | G / V | 省启动时间 |
| `--lazy-mode` | `-lzm` | 按需读取部分张量 | 启动/显存 | S | auto/on/off |
| `--repack` | `-nr` | 权重重排以适配量化内核 | 0~5% | S | 关掉常掉速 |
| `--mul-mat-q` | — | 实验性 mul_mat_q 内核 | 构建相关 | P | b12065 无此参数 |
| `--no-op-offload` | `-nopo` | 是否把 host 算子卸载到设备 | 0~3% | S | 默认开 |
| `--no-host` | — | 绕过 host buffer | 显存相关 | S | 显存紧张时试 |
| `--embeddings` | `-embd` | 嵌入模式 | 场景相关 | S | 不是通用推理轴 |

### 6. 自动适配 & 投机解码

| 参数 | 简写 | 作用的物理量 | 幅度 | 层级 | 适用 |
|---|---|---|---|---|---|
| `--fit` | — | 按剩余显存自动算 ngl / ctx | 只影响自动决策 | V | 懒人模式 |
| `--fit-target` | `-fitt` | 每卡预留 MiB | 同上 | G / V | 装得下时无差 |
| `--fit-ctx` | `-fitc` | 自动 ctx 下限 | 同上 | G / V | 默认 4096 |
| `--spec-type` | — | 投机解码类型 | **+50~60%** | V | 唯一能破带宽墙的杠杆 |
| `--spec-draft-n-max` | — | 草稿长度 | 2~3 最优 | V | 接受率随深度衰减 |
| `--spec-draft-p-min` / `--spec-draft-n-ubatch` | — | 草稿截断 | 实测都变差 | V | 不要动 |

`--spec-*` 需要模型自带 `nextn(MTP)` 头（`inspect_model.py` 会报）；
没有就换 `ngram-simple` / `ngram-cache` / 独立 draft 模型，收益小得多。
**bench 不支持任何投机参数**，必须服务级测。

## 四、CLI ↔ llama-cpp-python 别名

| CLI | Python (`Llama(...)` / `CreateChatCompletion`) | 备注 |
|---|---|---|
| `-ngl` | `n_gpu_layers` | `-1` auto、`-2` 全部 |
| `-c` | `n_ctx` | 0 = 从模型读 |
| `-b` / `-ub` | `n_batch` / `n_ubatch` | |
| `-t` / `-tb` | `n_threads` / `n_threads_batch` | |
| `-ctk` / `-ctv` | `type_k` / `type_v` | |
| `-fa` | `flash_attn` | |
| `-np` | `n_parallel`（server 概念） | |
| `-ngl 0` + `-t N` | `n_gpu_layers=0` | 纯 CPU |
| `--load-mode` | `use_mmap` / `mlock` 组合 | Python 侧无统一枚举 |

采样参数 `--temp` / `--top-p` / `--top-k` / `seed` 只影响输出内容，不进性能轴。

## 五、扫描顺序（完整版）

1. **探针**：本构建/设备接受哪些参数，记录 N/A
2. **MoE 分支**（若 expert_count > 0）：M0 溢出 → M1 `-ncmoe` → 再回主流程
3. `-ngl`（断崖，先确认全卸载）→ `-fa`（f16 KV 下对比）
4. `-b` → `-ub`（两者交叉，第二遍再扫一次）
5. `-ctk` → `-ctv`（pp + tg 一起看，并按显存约束取值）
6. `-d` 深度 / `-c` 服务级上下文
7. 调度类：`-t` `-tb` `-C` `-Cr` `--cpu-strict` `--poll` `--prio` `--numa`
8. 加载类：`-lm` `-lzm` `--repack` `-nopo` `--no-host` `--no-warmup`
9. 自动适配：`--fit` / `-fitt` / `-fitc`
10. **投机解码**（服务级）：先确认 `--spec-type` 收益，再扫 `n-max` 1..5
11. 差值 3~8% 的候选做交替 A/B 定论；第二遍迭代复核交互

## 六、判据

| 差异幅度 | 处理 |
|---|---|
| < 3% | 噪声，忽略。不要为 2% 改配置 |
| 3% ~ 5% | 需要交替 A/B 复现两轮以上才采信 |
| > 5% | 同批次内可信，可直接采用 |

跨批次漂移可达 10%，**任何两个不同时段测的数字都不可比**。
`global` 阶段必须 A B / B A 交替；`sweep` 阶段因为同进程同批次，天然可比。
