---
title: 怎么读一篇新论文：定位改动、对照生产、拆解 tradeoff（以 HorizonKV 为案例）
desc: 一份定位任意注意力/KV/服务论文的检查清单：改的是哪一层、对照的是不是生产基线、指标有哪些陷阱、代价落在哪；用 HorizonKV 完整走一遍，并用一个小实验检验块级打分的召回。
date: 2026/12/26
---

## 这一篇解决什么问题

每周都有新的"KV 缓存缩小 N 倍""长上下文提速 M 倍"的论文或仓库。读完前面的文章，你已经知道请求路径上每一段在做什么；这一篇给一个固定的流程，把任何一篇新工作放回那张图上，回答三个问题：

1. 它改的是哪一层？需不需要重新训练？
2. 它对照的基线，是不是 2026 年生产系统实际在用的做法？
3. 它省下了什么，又把代价转移到了哪里？

读完你能：拿到一篇新论文，在 30 分钟内写出一页"它是什么、和生产差多远、值不值得跟进"的评估；并能自己用模型 config 复核论文里的内存数字。

**预计用时：** 全篇约 8 小时（阅读 3 + 动手 5：复核脚本与案例 2 小时，按清单自选 2–3 篇新论文写评估 3 小时）；两周核心路线只读其中一部分，见 [00 篇路线图](00-overview.md)。

配套代码：[14_check_claims.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/14_check_claims.py)。

## 检查清单

下面的决策树是清单的第一步：定位它改了哪一层。点击选项走到叶子，会看到这一层应当对照的基线和该看的指标。

<div class="viz" id="viz-14-tree"></div>
<script src="/llm-fundamentals/assets/14-paper-tree.js"></script>

试一试：点"需要：改了模型结构 → 注意力的计算方式"，先预测叶子让你对照什么基线（预期：同等训练 token 的全注意力模型 + Qwen3.8/Kimi Linear/DeepSeek-V4 这类混合架构），再看图核对；然后走"不需要 → 减少要读/存的 KV → 能：放在别处"，预期对照对象变成 Quest、ShadowKV、RetrievalAttention 这类可取回方法。

### 第一步：它改的是哪一层

按"采用它需要付出的代价"从高到低排列：

| 层 | 例子 | 采用需要什么 | 谁能采用 |
|---|---|---|---|
| 模型结构（需要预训练或继续预训练） | Gated DeltaNet/KDA 混合、DeepSeek-V4 的 CSA/HCA、Qwen 的 QSA、MoBA、MLA | 重新训练或长时间继续预训练 | 模型厂商 |
| 后训练（权重要更新，但不改结构） | SFT、RL、蒸馏、小的门控/路由模块训练 | 一次微调 | 模型厂商或有训练资源的团队 |
| 训练无关的推理方法 | KV 淘汰（H2O、SnapKV、StreamingLLM）、按页选 KV（Quest）、KV 量化、KV 下放到 CPU/SSD | 改推理引擎，权重不动 | 推理 infra 团队 |
| kernel | FlashAttention、FlashInfer、融合算子 | 换 kernel，数学等价 | 推理/训练 infra |
| 服务系统 | PagedAttention、连续批处理、前缀缓存、prefill/decode 分离 | 改调度与内存管理 | 推理 infra |
| 存储 | KV 跨请求持久化、分层存储（HBM→DRAM→SSD） | 改存储层与 I/O 路径 | 推理 infra |

判断方法：看论文的方法部分有没有"训练""继续预训练""fine-tune"；看代码里有没有改权重文件；看它跑实验用的是现成检查点还是自己训的模型。"training-free"（训练无关）这个词要核实：很多方法虽然不改主干权重，但要离线跑一遍统计或训一个小模块，这同样是部署成本。

### 第二步：它对照的是不是生产基线

2026 年生产里的长上下文推理大致是这样（各篇详细讲）：

- **引擎**：vLLM 或 SGLang，注意力用 FlashAttention/FlashInfer kernel，KV 用分页管理（[第 7 篇](07-serving-systems.md)），开前缀缓存，多请求连续批处理。
- **KV 精度**：FP8 很常见，新模型开始用 NVFP4。例如 [arXiv 2612.17856](https://arxiv.org/abs/2612.17856) 中 vLLM 的 Qwen4-35B-A3B 配方默认用 NVFP4 KV（SGLang 的配方用 BF16），并报告 NVFP4 池能放下 BF16 的 2.1 倍 token。
- **模型本身已经省了 KV**：GQA/MLA 是标配；2026 年的前沿模型是混合架构——Qwen4-35B-A3B 是 30 层 Gated DeltaNet + 10 层 QSA 稀疏注意力，Kimi Linear 是 KDA 与 MLA 3:1 混合，DeepSeek-V4 是 CSA/HCA 交错（[第 11 篇](11-kv-compression.md)、[第 12 篇](12-sparse-attention.md)、[第 13 篇](13-linear-attention-hybrid.md)）。

所以要问：

- 基线是"bf16 全量 KV、batch=1、HuggingFace 默认实现"，还是"FP8/NVFP4 KV、FlashAttention、vLLM/SGLang"？前者通常会把收益放大好几倍。
- 同类方法比全了吗？训练无关的"淘汰"类方法应该和同类比；"可取回"类（KV 放到别处、按需读回）还应该和 Quest、ShadowKV、RetrievalAttention 这类可取回方法比，而不只和会永久丢信息的淘汰法比。
- 用的模型是 2026 年的混合模型，还是 2024 年的纯全注意力模型？对纯全注意力模型省 KV 的方法，用在已经只有 1/4 层存 KV 的混合模型上，收益会小很多。
- 它测的负载形状和你的一样吗？输出长（长推理链、长生成）的负载以 decode 为主，瓶颈是带宽和 KV 容量；提示长、回答短（RAG、长文档问答）的负载以 prefill 为主，瓶颈是算力和首 token 延迟（Time To First Token，TTFT）。只优化其中一边的方法，换到另一种负载上收益可能接近零（[第 4 篇](04-inference-kv-cache.md)、[第 5 篇](05-gpu-performance-model.md)）。
- 它和生产里已经开着的优化兼容吗？重点看投机解码/MTP（验证失败要回滚，KV 淘汰或递推状态能不能回滚）和前缀缓存（按请求动态改写或淘汰 KV 的方法，常常让跨请求共享的 KV 块不再可复用）。论文如果关掉这两项做对比，要问开着时收益还剩多少（[第 4 篇](04-inference-kv-cache.md)、[第 7 篇](07-serving-systems.md)）。

论文主题是 MoE 时，第二步还要对照 [第 9 篇](09-mixture-of-experts.md) 的问题（专家数与激活数、负载均衡、专家并行（Expert Parallelism，EP）通信能否隐藏）；主题是量化（权重或 KV 精度）时，对照 [第 5 篇](05-gpu-performance-model.md)（字节数如何决定 decode 速度）和 [第 11 篇](11-kv-compression.md)（KV 量化与压缩的生产基线）。

### 第三步：指标有哪些陷阱

| 陷阱 | 为什么误导 | 应该看什么 |
|---|---|---|
| 只报大海捞针（needle in a haystack） | 找一个插入的随机数字，只测"能不能取回一条精确信息"；很多真实任务需要综合多处信息 | RULER 多种子任务、LongBench 这类真实任务、多事实密集检索 |
| prefill 和 decode 速度混在一起 | 方法可能只加速一个阶段（典型例子：MoBA 论文评测里只在 prefill 用 MoBA、生成切回全注意力，见 [第 12 篇 MoBA 一节](12-sparse-attention.md)） | 分开报 TTFT 和每输出 token 延迟（Time Per Output Token，TPOT），并说明上下文长度 |
| batch=1 | 单请求时带宽和显存都很宽裕；生产里几十上百个并发 | 吞吐-延迟曲线、并发数 vs 每 token 延迟 |
| 只报"KV 缩小 N 倍" | 内存省了，读取慢了或精度掉了；或者内存搬到了 CPU/SSD | 端到端速度、精度、新增的 I/O 与主机内存 |
| 自报数字（self-reported） | 未经同行评审或第三方复现 | 有没有开源代码、复现脚本、原始日志；自己能不能跑出来 |
| 和自己调过的基线比 | 基线参数（窗口、预算、精度）可能没调好 | 基线是否用了官方实现、同等内存预算 |
| 超出模型原生上下文长度 | 模型本身在原生长度之外就不行，和方法无关 | 测试长度是否在模型 `max_position_embeddings` 之内 |

### 第四步：代价转移到了哪里

| 维度 | 要问的问题 |
|---|---|
| 显存 | GPU 上常驻多少？随长度和并发怎么增长？ |
| 带宽 | decode 每步读多少字节？有没有新增 PCIe/NVMe 读取，在高并发下会不会成为瓶颈？ |
| 计算 | 选 KV 的打分、索引维护要多少额外计算？ |
| 精度 | 在哪些任务上掉点？最坏情况（信息密集、需要多处证据）怎样？ |
| 重训成本 | 需要预训练、继续预训练、后训练（[第 15 篇](15-post-training-rl.md)）还是只是离线统计？ |
| 硬件锁定 | kernel 只支持某一代 GPU 或某个平台吗？ |
| 工程复杂度 | 和分页 KV、前缀缓存、投机解码、张量并行（Tensor Parallelism，TP）能否共存？ |

## 案例一：HorizonKV（HKV）

材料：[GitHub 仓库 README](https://github.com/ashhart/HKV)（下文数字全部出自 README 当前版本，我直接读取了 README；作者的 [推文](https://x.com/ashxhart/status/2136782187806560262) 我没能读取，未使用）。README 声明所有数字对应 `reports/` 目录下的 JSON 记录文件（receipt），即作者自己运行、自己报告。

### 它说自己做了什么

把 README 的描述翻译成本系列的术语：

- **对象**：现成的预训练模型，不改主干权重。README 列出的模型有 Qwen4-35B-A3B、Qwen3-30B-A3B-Instruct-2507、Meta-Llama-3.1-8B-Instruct、Qwen2.5-7B、Qwen2.5-1.5B。
- **平台**：Apple MLX + Metal，自写 Metal 的 int8 FlashDecoding kernel。
- **离线分析（作者称为 tomography）**：对每个（层，KV 组）跑一次分析，按幂律给不同的头分配不同数量的 KV 槽位。README 称耗时"几秒到约 2 分钟"，Llama 上 12–18 秒，Qwen3-30B 上 12.6 秒。
- **分层 KV**：GPU 上固定大小的工作集——开头的 16 个 sink token、最近的热 token、int8 的中间层、按两种策略挑出的重要 token。总大小固定在 10–56 MiB，与上下文长度无关。
- **冷 KV 放 NVMe**（作者称 L4）：被挤出 GPU 的 KV 以 int8、每 16 token 一块（Qwen4 上改为 4 token 一块，与 QSA 索引器的 4 token 压缩粒度对齐）写到 SSD，用 macOS 的 `F_NOCACHE`（绕过系统页缓存的直接 I/O），所以主机内存常驻为 0。每块再存一份逐维的 `[min, max]` 包围盒作为索引，decode 时用 $\text{UB}(q,b) = s_b(\max(q,0)\cdot b_{\max} + \min(q,0)\cdot b_{\min})$ 估算这块里最大可能的点积，取 top-k 块从 SSD 读回。这正是 Quest 的按页上界打分（[第 12 篇](12-sparse-attention.md)），只是页放在了 SSD 上。
- **可选的训练**：仓库带一个 admission gate（决定哪些 token 进 GPU 中间层）的训练脚本 `scripts/33_train_admission_gate.py`，README 称约 2 分钟、不更新主干。
- **范围限制**：README 明确说 MLA 模型（DeepSeek-V2/V3）还不支持。

### 主要声称（据 README 自述）

| 模型与设置 | 声称 |
|---|---|
| Qwen4-35B-A3B（MLX 4-bit），1M token 单请求 | 10 层全注意力的 GPU KV 从 25.00 GiB 降到 10.00 MiB（2,560 倍）；NVMe 上 10.40 GiB；主机内存 0；8 个深度的口令检索 6/8 成功；decode 60.4 tok/s |
| Qwen3-30B-A3B（48 层全注意力），256K | GPU KV 42.38 MiB vs 全量 24,582 MiB（580 倍）；128K 下 10/10 检索成功 |
| Llama-3.1-8B，LongBench 6 个任务，GPU KV 都约 56 MiB | HKV+L4 bf16 平均 58.12，全量 KV 55.75；不开 L4 时 38.92；H2O 33.93、SnapKV 27.94、PyramidKV 26.32、StreamingLLM 17.71 |
| Llama-3.1-8B，64K 中插入 500 个随机事实 | HKV+NVMe 95%（19/20），全量 KV 95%；不开 L4 的纯固定内存模式 0%，H2O/PyramidKV 0% |

### 按清单走一遍

**第一步：哪一层？** 训练无关的推理方法 + 存储层（KV 分层，冷数据放 SSD）+ kernel（Metal int8 decode）。主干权重不动，但有两项离线成本：每个模型做一次头分析；若用 admission gate，还要训练一个小模块。在决策树里走"不需要训练 → 减少 KV → 能取回"这一支。

**第二步：基线是不是生产基线？** 逐项看：

- **自己复核 KV 数字。** 运行配套脚本：

```
== 1. 复核 Llama-3.1-8B 的全量 KV（32 层，8 个 KV 头，head_dim 128，bf16）
  T=  131072:    16384.0 MiB
  README 写 128K 全量 16,388.0 MiB；HKV 56.61 MiB -> 比值 289.5
== 2. 复核 Qwen4-35B-A3B 声称（10 个全注意力层，1M token 25.00 GiB）
  反推每 token 每层 KV = 2560 字节；25 GiB / 10 MiB = 2560x
  由 config 算 bf16 K+V = 2048 字节/token/层 -> 1M token 20.00 GiB
  arXiv 2612.17856：bf16 含索引器 20.3 MiB/千token -> 1M 20.30 GiB；NVFP4 5.9 MiB/千token -> 5.90 GiB
  若对照 vLLM 配方的 NVFP4 KV（约 5.9 GiB），压缩比 = 604x；对照 SGLang 的 BF16（约 20.3 GiB）= 2079x；README 对照 MLX 25 GiB = 2560x
  NVMe 10.40 GiB / 1M token = 1065 字节/token/层（int8 + 索引）
```

  Llama 的数字对得上（16,384 MiB 加上少量开销）。Qwen4 的"stock 25.00 GiB"比按 config 算出的 bf16 K+V（20.00 GiB）和独立部署报告的 bf16 含索引器（约 20.3 GiB）都大，README 没有解释每 token 每层 2560 字节从何而来——可能是 MLX 实现里额外的缓存或对齐，我无法从 README 判断。注意 README 自己的数字是自洽的：64K 时 stock 1,600 MiB、256K 时 6,400 MiB，都对应每 token 每层 2,560 字节。更重要的是，"stock"取决于引擎怎么存 KV。2612.17856 记录的 H100 部署里，vLLM 和 TokenSpeed 的 Qwen4 配方默认用 NVFP4 KV（该报告指出 Hopper 没有 NVFP4 硬件支持，这只是配方默认值），1M token 约 5.9 GiB；SGLang 的配方用 BF16，约 20.3 GiB。对照 NVFP4，GPU KV 的缩小倍数约 600 倍；对照 BF16 约 2,080 倍；README 的 2,560 倍是对照 MLX 的 25 GiB。三个数都很大，但"缩小多少倍"完全由基线决定，评估时要写明对照的是哪个。

- **对照引擎。** 所有"Stock/Teacher"基线都是同一台 Mac 上 MLX 的 bf16 全量 KV、batch 1–5。对 Mac 本地推理，MLX 或 llama.cpp 确实就是生产基线，这一点是公平的；但数字不能外推到 vLLM/SGLang + H100 的服务场景。
- **对照方法。** 比较了 H2O、SnapKV、PyramidKV、StreamingLLM——它们都是永久淘汰 KV 的方法。HKV 开 L4 后能从 SSD 取回被淘汰的 KV，属于"可取回"类，应当和 Quest、ShadowKV、RetrievalAttention 等比较，README 没有这些对比。拿可取回方法去比淘汰方法，在 500 个随机事实这种测试上赢是必然的（淘汰法 0%）。
- **对照模型。** Qwen4-35B-A3B 本身只有 10/40 层存 KV，且自带 QSA 稀疏注意力。README 也写了：Qwen4 的 1M 检索依赖模型内置的 QSA 索引器加上 HKV 的 NVMe 层；纯固定内存的流式模式在 Qwen3-30B 的 256K 上是 0/8。

**第三步：指标陷阱。**

- **检索类指标为主。** 1M 的 6/8、128K 的 10/10、500 事实的 19/20 都是"找口令"类任务，样本数 8–20 个。真实任务只有 Llama-3.1-8B 上 LongBench 6 个子任务。
- **"超过全量 KV"要谨慎看。** LongBench 58.12 vs 55.75 的主要差异来自 2WikiMQA 一项（59.83 vs 42.33）；其余 5 项有升有降。一个近似方法在单项上大幅超过精确计算，更可能来自该子任务的样本量或评测噪声，不能说明方法更好；需要看样本数和多次运行的方差，README 没给。
- **速度对比的基线是慢基线。** Qwen3-30B 256K 下"decode 快 5.10 倍"，对照的是 MLX 全量 KV 的 11.5 tok/s；在 vLLM + FlashAttention + FP8 KV 上，全量 KV 的 decode 速度不会随长度下降这么多（这是我的判断，没有在同一模型上实测）。
- **batch 很小。** 最大 B=4–5。NVMe 读取在高并发下会排队，README 没有并发扩展曲线。
- **全部自报。** 有代码和复现命令（`pytest` 38 个测试、各 receipt 的生成脚本），可以自己跑；没有第三方复现。
- **原生长度之外。** README 自己指出 Llama-3.1-8B 在 1M 是 0/8，因为超出 128K 原生 RoPE 范围——这是诚实的披露，也说明"1M 恒定内存"不等于"1M 可用"。

**第四步：代价转移到哪里。**

| 维度 | HKV 的情况 |
|---|---|
| 显存 | GPU KV 恒定 10–56 MiB——主要收益 |
| 存储与带宽 | KV 搬到 NVMe，随长度线性增长（1M 时 10.40 GiB）；每步 decode 要从 SSD 读回 top-k 块，SSD 带宽和延迟成为新瓶颈，多请求时竞争同一块盘 |
| 计算 | 每步对所有块的包围盒打分（索引是 KV 的约 1/16，仍随长度线性增长） |
| 精度 | 纯固定内存模式在密集随机事实上 0%（README 自述）；开 L4 后恢复 |
| 重训成本 | 每模型离线分析几秒到 2 分钟；可选门控训练约 2 分钟 |
| 硬件锁定 | Metal kernel + macOS `F_NOCACHE`，只能在 Apple Silicon 上跑；移植到 CUDA 需重写 kernel 和 I/O 路径（Linux 上对应 `O_DIRECT` 或 GPUDirect Storage） |
| 工程复杂度 | 6 层存储层级、每模型的适配文件（如 `qwen4_hkv.py`）；与分页 KV、前缀缓存、连续批处理的组合没有讨论；MLA 不支持 |

### 结论（一页评估的写法）

HKV 是一个训练无关的 KV 分层系统，面向 Apple Silicon 单机长上下文推理：把 Quest 式按页上界检索和 int8 KV 放到 SSD 上，换取恒定的 GPU 显存。对"在一台 Mac 上用小 batch 跑 1M 上下文"这一场景，它的思路有用，代码可复现。它离数据中心生产服务较远：基线是 MLX bf16 而非 vLLM/SGLang + FP8/NVFP4；没有和可取回类方法比较；没有并发扩展数据；所有数字为自报。跟进的话，第一件事是在同一台机器上跑它的 `pytest` 和一个 receipt，确认数字可复现；第二件事是自己加 Quest 基线。

## 案例二（指针）：MoBA

MoBA（[arXiv 2502.13189](https://arxiv.org/abs/2502.13189)）的四步评估在 [第 12 篇的 MoBA 一节](12-sparse-attention.md)，结论一句话：它只在 prefill 用稀疏注意力、生成阶段切回全注意力，所以收益是长 prompt 的 TTFT，decode 的 KV 读取和显存都不变——读这类论文时先找"decode 时用的是什么注意力"那一句。

## 小实验：块级打分会不会漏掉重要的 key

HKV 的 L4 和 Quest 用每块 key 的逐维 min/max 算点积上界给块打分，MoBA 用块均值打分。[第 12 篇](12-sparse-attention.md)在块内 key 相关的设置下比过两者（Quest 远好于块均值）。这里换一个对 Quest 不利的设置作补充：key 是互相独立的随机向量，同一块里的 key 毫无关系。8192 个 key、维度 $d=128$、每块 16 个、保留 64 块（12.5%），8 根针各是"随机 key + $0.6q$"：

```python
kp = k.view(T // page, page, d)                                      # [pages, page, d]
kmax, kmin = kp.max(1).values, kp.min(1).values                      # [pages, d]
ub = (q.clamp(min=0) * kmax + q.clamp(max=0) * kmin).sum(-1)          # [pages] 上界（Quest/HKV）
mean_score = kp.mean(1) @ q                                          # [pages] 块均值（MoBA）
```

```
  d=128 page=16 AMP=0.6；随机选页的期望命中率 = 12.5%
  seed 0：精确 top-32 里有 8 根针，其余 24 个是碰巧分数高的普通 key
  seed 0：top-32 召回 上界 31.25% / 块均值 50.00%；8 根针命中 上界 6/8 / 块均值 4/8
  20 个 seed 平均：8 根针命中 上界 5.65/8，块均值 5.20/8（随机选页约 1.00/8）
```

怎么读：

- **看针，别看 top-32 召回。** 精确 top-32 里只有 8 个是针，另外 24 个是随机数据里碰巧分数偏高的普通 key，它们的分数只比别的 key 高一点，任何块级打分都几乎认不出来，选中与否接近随机（12.5%）。所以"上界 31% vs 块均值 50%"主要是这 24 个噪声 key 的运气，不能说明块均值更好。
- **针的命中率才是有意义的指标**：20 个随机种子平均，上界选中 5.65/8，块均值 5.20/8，随机选只有 1/8。两种打分都明显好于随机，但都漏掉约 1/3 的针，Quest 的优势远小于第 12 篇。
- **为什么和第 12 篇差这么多**：上界打分的松紧取决于块内 key 有多相似。第 12 篇的块内 key 只差一点噪声，min/max 包围盒很紧，块里有一个对齐的 token，上界就明显升高；这里 128 维独立随机 key 的包围盒在每一维都很宽，所有块的上界都偏大、彼此差不多，针带来的那点抬升容易被淹没。块均值则在两个设置里都会被同块其余 15 个 key 稀释。

结论：块级打分的召回率不是方法本身的常数，取决于 key 的分布和针的强度。论文只在一种数据上报召回率时，要问它的 key 分布像不像真实模型；这也是这类方法必须在"多事实密集"的真实任务上验证、MoBA 必须训练模型去适应自己门控的原因。

<div class="callout prod"><strong>生产中怎么做：</strong>团队里评估一篇新 KV/注意力论文，常见做法是：先在 vLLM 或 SGLang 的当前版本上，用目标模型（2026 年多为混合架构 MoE）和目标精度（FP8/NVFP4 KV、前缀缓存打开）建立基线，再在真实请求分布下测吞吐-延迟曲线和 P99，同时跑长上下文质量集（RULER、LongBench 及内部任务）。训练无关的方法若要进生产，还要回答它和分页 KV、前缀缓存、投机解码、张量并行能否共存。需要重新训练的方法，只能由模型厂商在下一个模型版本里采用，推理 infra 的工作是提前准备 kernel 和缓存布局。</div>

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>在 H100 上用 vLLM 跑 Qwen4-35B-A3B 的 1M token 单请求与 B=4，记录 NVFP4 KV 下的显存与 decode 速度，与 HKV README 中 MLX 的数字并排比较。</div>

## 读论文时怎么定位

这一篇本身就是"怎么定位"。速查版：

1. 一句话写出它改的是请求路径上的哪一格（见 [总览](00-overview.md) 的交互图），需不需要训练。
2. 写出生产基线（引擎、KV 精度、模型架构），对照论文用的基线，标出差距。
3. 找到 prefill/decode、批大小、任务类型、是否自报四个事实。
4. 填代价表的七行。
5. 给结论：谁能用、在什么场景下有用、跟进的第一步是什么。

## 动手练习

**练习 1：复核 Qwen3-30B-A3B 的 KV。** 在 `14_check_claims.py` 里加入 Qwen3-30B-A3B 的复核：读其 [config.json](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/blob/main/config.json)，算 256K token 的 bf16 全量 KV，和 README 的 24,582 MiB 对比。**预期：**config 为 48 层、4 个 KV 头、head_dim 128，每 token 98,304 字节（96 KiB），256K（262,144）token 时 24,576 MiB，与 README 相差 6 MiB（运行开销）。

<details markdown="1"><summary>参考解答</summary>

```python
L, H_kv, d_h, b = 48, 4, 128, 2                 # 来自 config.json
per_tok = L * 2 * H_kv * d_h * b                # 每 token KV 字节，公式见第 4 篇
print(per_tok, per_tok * 262144 / 2**20)        # 98304  24576.0
```

README 的 24,582 MiB 比理论值多 6 MiB（约 0.02%），量级合理（分配对齐或少量元数据）。这说明 README 的 Qwen3 基线就是标准 bf16 全量 KV，与 Qwen4 那个对不上 config 的"2560 字节/token/层"不同。
</details>

**练习 2：改小实验的设置。** 用命令行参数改小实验的设置：`python 14_check_claims.py 128 64 0.6`（页大小 16→64）、`python 14_check_claims.py 128 16 0.3`（针减弱一半）、`python 14_check_claims.py 16 16 0.6`（维度变小），看最后一行。**预期：**（本机实测，固定种子应完全一致）：页变大时上界 3.25/8、块均值 2.80/8；针减弱时上界 2.45/8、块均值 3.25/8；维度 16 时上界 2.60/8、块均值 1.85/8。默认设置为 5.65/8、5.20/8。

<details markdown="1"><summary>参考解答</summary>

- 页变大：每页 64 个独立随机 key，包围盒更宽、均值稀释更重，两种打分都更容易漏针。
- 针减弱：单根针对上界的抬升（约 $0.3\lVert q\rVert^2$）不足以从宽包围盒里冒出来，上界退化；块均值仍能感到一点抬升，反而更好——说明"上界打分一定更安全"不成立，取决于 key 分布。
- 维度变小：针的点积优势同比变小，包围盒变紧的好处抵不过，两者都下降。
- 结论：块级打分的召回不是方法的常数，评估论文时要看它在什么 key 分布上测。
</details>

**练习 3：自选论文写一页评估。** 从 arXiv 自选一篇 2025–2026 年的 KV/稀疏注意力/服务论文，按本文四步写一页评估。**预期：**能明确写出"需要/不需要训练""对照基线是否为生产基线""prefill 还是 decode 受益"三个结论，每个结论都附论文原文节号。

<details markdown="1"><summary>参考解答</summary>

可以对照第 12 篇 MoBA 一节检查自己的格式：每个结论一句话 + 原文引用（如"§3.3：MoBA is used for prefill only"）。常见遗漏：没写清对照引擎和 KV 精度；没区分 TTFT 与 TPOT；没写并发数。没有唯一答案，但三个结论缺任何一个都算没完成。
</details>

**练习 4：KV 显存瓶颈下稀疏注意力有没有用。** 假设你的服务瓶颈是"128K 请求并发数受 KV 显存限制"，用第 12 篇的 MoBA 一节回答：MoBA 有帮助吗？再对 DSA 回答同一个问题。**预期：**MoBA 没有（decode 用全注意力，KV 不变）；DSA 也不直接减少 KV 容量（读时选择，KV 全保留），但它建在 MLA 上、KV 本来就小，并发上限要按 MLA 的每 token 字节算。

<details markdown="1"><summary>参考解答</summary>

两者都是"读时决定"，不删 KV。真正减少 KV 容量的是第 11 篇的手段（GQA/MLA、CSA/HCA 压缩、FP8/NVFP4 KV）或写时淘汰（会丢信息）。所以"并发受 KV 显存限制"这个问题，读稀疏注意力论文时要看它是否同时改了 KV 存储，而不是只看"稀疏度"。
</details>

## 自检：你现在应该能

- 给任意一篇注意力/KV/服务论文，在 5 分钟内说出它属于第一步表格的哪一层、需不需要训练；
- 写出 2026 年长上下文推理的生产基线（引擎、KV 精度、模型架构）并指出论文基线和它的差距；
- 列出至少 4 个指标陷阱（大海捞针、prefill/decode 混报、batch=1、自报数字……）并各给一个反例；
- 用 config 和"每 token KV 字节 = L × 2 × H_kv × d_h × b"复核一篇论文的内存数字；
- 解释为什么同一个块级打分方法，在不同 key 分布下召回可以差一倍以上。

## 延伸阅读

- HorizonKV：[github.com/ashhart/HKV](https://github.com/ashhart/HKV)（README 与 `reports/` 下的 JSON 记录）。
- MoBA：[arXiv 2502.13189](https://arxiv.org/abs/2502.13189)（评估见 [第 12 篇](12-sparse-attention.md)）。
- Qwen4-35B-A3B 部署分析：[arXiv 2612.17856](https://arxiv.org/abs/2612.17856)（生产基线数字的来源）；[Qwen4-35B-A3B 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)。
- S. Keshav，[How to Read a Paper](https://web.stanford.edu/class/ee384m/Handouts/HowtoReadPaper.pdf)：三遍阅读法，可以和本文的清单配合使用。
