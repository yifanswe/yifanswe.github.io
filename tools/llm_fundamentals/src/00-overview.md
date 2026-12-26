---
title: 总览：一个请求从文本到输出经过什么
desc: 用 Qwen3-8B 的真实形状跟着一个请求走完分词、嵌入、注意力、MLP、logits、采样；预告 2026 年混合架构；给出两周 84 小时学习路线和全系列符号表。
date: 2026/12/26
---

## 这一篇解决什么问题

你在推理服务里发出一个请求 `"The capital of France is"`，几十毫秒后流式收到 `" Paris"`。这一篇把中间发生的每一步列出来：每一步的输入输出是什么张量、形状多大、花的是算力还是显存带宽，以及这个系列的哪一篇细讲它。

读完你能：

- 画出大语言模型（Large Language Model，LLM）一次前向计算的完整数据流，并标出每一步的张量形状；
- 说清 prefill（处理提示）和 decode（逐个生成）为什么是两种完全不同的负载；
- 用 `config.json` 算出一个模型每个 token 占多少键值缓存（Key-Value Cache，KV Cache），并说出 2026 年混合架构模型为什么小得多；
- 知道训练和推理在哪里分叉，以及训练 infra、推理 infra 两个方向各该重点读哪几篇。

**预计用时：** 全篇约 2 小时（阅读 1 + 动手 1）；两周核心路线只读其中一部分，见 [00 篇路线图](00-overview.md)。

本篇的讲解顺序参考了 Jay Alammar 的 [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)：先把模型当黑盒看"输入一串 token、输出下一个 token"，再打开看一层里的注意力和 MLP（全连接网络），最后看逐个 token 生成的循环。区别是这里一律用张量形状和真实数字代替插图里的示意。

## 先看黑盒：语言模型只做一件事

语言模型（language model）的接口只有一个：输入一串整数（token id），输出词表里每个 token 作为"下一个 token"的分数。生成一段话，就是反复调用这个接口：把输出抽样成一个 token，拼到输入末尾，再调用一次。

所以"模型"本身是一个确定的函数，没有状态；所有"生成"的行为都在外面那个循环里。推理服务系统做的大部分工作——KV 缓存、批处理、调度——都是为了让这个循环跑得更便宜。

## 一次请求的完整路径

下面的交互图是本篇的主线。点击每个阶段，能看到稠密模型 Qwen3-8B 在这一步的张量形状，以及哪篇文章细讲它。切换 prefill / decode 可以看到同一个模型在两个阶段的形状差别。

<div class="viz" id="viz-00-pipeline"></div>
<script src="/llm-fundamentals/assets/00-pipeline.js"></script>

试一试：图默认选中"注意力 ×36"。先预测切到 decode 后 Q 和 K/V 的形状哪一维变成 1、分数矩阵是什么形状，再切换核对。

主例用 2025 年发布的稠密模型 Qwen3-8B。它的结构就是"教科书 Transformer"加上 2024–2025 年已成标配的分组查询注意力（GQA），第 2 篇写的 GPT 和它只差尺寸。下面的数字来自它在 Hugging Face 上的 [config.json](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)：

| 项目 | 值 | config 字段 |
|---|---|---|
| 层数 L | 36，每层都是全注意力 + MLP | `num_hidden_layers` |
| 模型宽度 D | 4096 | `hidden_size` |
| Query 头数 H / KV 头数 H_kv | 32 / 8 | `num_attention_heads` / `num_key_value_heads` |
| 头维度 d_h | 128 | `head_dim` |
| FFN 中间维度 ff | 12288（SwiGLU） | `intermediate_size` |
| 词表 V | 151,936 | `vocab_size` |
| 输出头与嵌入共享权重 | 否 | `tie_word_embeddings: false` |

逐步说明（行向量写法 $y = xW$，$W$ 形状 `[in, out]`；`B` 是批大小，`T` 是这一步送进模型的 token 数；符号见文末 [符号表](#符号表)）：

1. **分词（tokenization）**：分词器（tokenizer）把字符串切成子词，再查表得到整数。常见算法是字节对编码（Byte Pair Encoding，BPE）。输出 `[B, T]` 个整数，取值 `[0, 151936)`。这一步在 CPU 上做，开销可以忽略。
2. **词嵌入（embedding）**：一个形状 `[V, D] = [151936, 4096]` 的矩阵（约 6.2 亿参数），用 token id 当行号取出对应行。输出 `[B, T, 4096]`。这一步没有乘法，只是按索引取数。
3. **36 个 Transformer 层**：每层两个子模块，输入输出形状都是 `[B, T, 4096]`，所以可以一层层叠：
   - **注意力（attention）**：让每个位置从前面所有位置收集信息。$x$ 乘 `[4096, 32×128]` 得到 Query，切成 32 个头 `[B, 32, T, 128]`；乘 `[4096, 8×128]` 得到 Key 和 Value，各 `[B, 8, T, 128]`。每 4 个 Query 头共用一组 K/V，叫分组查询注意力（Grouped-Query Attention，GQA）。K 和 V 被保存下来，就是 KV 缓存。细节见 [从零写一个 GPT](02-gpt-from-scratch.md)。
   - **多层感知机（Multi-Layer Perceptron，MLP）**：对每个位置独立做"升维 4096→12288、非线性、降维 12288→4096"，位置之间不交换信息。每层 MLP 约 1.5 亿参数，全模型约 2/3 的参数在这里。
   - 每个子模块外面套着残差连接（residual connection，把输入加回输出）和归一化（normalization），保证几十层叠起来能训练。
4. **输出头（LM head）**：取最后一个位置的向量 `[B, 4096]`，乘以 `[4096, 151936]` 的矩阵，得到每个 token 的分数 logits `[B, 151936]`。
5. **采样（sampling）**：把 logits 除以温度 τ 后做 softmax 变成概率，按概率抽一个 token。温度和 softmax 在 [线性代数速回](01-linear-algebra-refresher.md#softmax) 里有交互图。

运行 [00_model_shapes.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/00_model_shapes.py)，第一段打印的就是上面每一步的形状（真实输出）：

```
== Qwen3-8B 数据流（B=1；prefill T=1024，decode T=1）
  [prefill] ids [1,1024] -> 嵌入查表 W_emb[151936,4096] -> x [1,1024,4096]
  [prefill] 注意力 ×36: q=x@W_q[4096,4096] -> [1,32,1024,128]；k,v=x@W_k/W_v[4096,1024] -> [1,8,1024,128]；o=…@W_o[4096,4096] -> [1,1024,4096]
  [prefill] MLP ×36: gate/up [4096,12288] -> [1,1024,12288]，down [12288,4096] -> [1,1024,4096]
  [prefill] 输出头: 最后位置 [1,4096] @ W_lm[4096,151936] -> logits [1,151936]
  [decode ] ids [1,1] -> 嵌入查表 W_emb[151936,4096] -> x [1,1,4096]
  [decode ] 注意力 ×36: q=x@W_q[4096,4096] -> [1,32,1,128]；k,v=x@W_k/W_v[4096,1024] -> [1,8,1,128]；o=…@W_o[4096,4096] -> [1,1,4096]
  [decode ] MLP ×36: gate/up [4096,12288] -> [1,1,12288]，down [12288,4096] -> [1,1,4096]
  [decode ] 输出头: 最后位置 [1,4096] @ W_lm[4096,151936] -> logits [1,151936]
```

**每个 token 占多少 KV 缓存**。存 KV 的每一层，每个 token 存 K 和 V 两份，每份 $H_{kv} \times d_h$ 个数。全系列统一用这个公式（推导见 [第 4 篇](04-inference-kv-cache.md)）：

$$\text{每 token KV 字节} = L_{attn} \times 2 \times H_{kv} \times d_h \times b$$

$L_{attn}$ 是存 KV 的层数（稠密模型等于 L），$H_{kv}$ 是 KV 头数，$d_h$ 是头维度，$b$ 是每元素字节数（bf16 为 2）。Qwen3-8B：$36 \times 2 \times 8 \times 128 \times 2 = 147456$ 字节 = 144 KiB。脚本后面几段的真实输出（同时算了 Llama-3.1-8B 作对照，config 读自公开镜像 [NousResearch/Meta-Llama-3.1-8B](https://huggingface.co/NousResearch/Meta-Llama-3.1-8B/blob/main/config.json)）：

```
== Llama-3.1-8B
  每层参数 218.1M，总参数 8.030B
  每 token KV = 131072 字节 = 128 KiB
    8192 token 的 KV：1.00 GiB
  131072 token 的 KV：16.00 GiB
  decode 每 token 约 2*N FLOPs = 16.1 GFLOPs（不含注意力）
== Qwen3-8B
  每层参数 192.9M，总参数 8.191B
  每 token KV = 147456 字节 = 144 KiB
    8192 token 的 KV：1.12 GiB
  131072 token 的 KV：18.00 GiB
  decode 每 token 约 2*N FLOPs = 16.4 GFLOPs（不含注意力）
```

从这组数字能读出整个系列的动机：

- 稠密全注意力模型每 token 一百多 KiB。Qwen3-8B 存 128K token 要 18 GiB KV，比 bf16 权重（约 16 GB）还大，而且每个并发请求再加一份。
- decode 每生成一个 token，都要从显存读一遍全部权重（约 16 GB）和该请求的 KV，计算量却只有约 16 GFLOPs。读数据的时间远大于算的时间，decode 受显存带宽限制，见 [GPU 性能模型](05-gpu-performance-model.md)。
- 所以 2026 年的前沿模型在两处动刀：让每 token 只读一部分参数（MoE），让 KV 变小或不随长度增长（KV 压缩、稀疏注意力、线性注意力）。下一节预告一个把这些全用上的模型。

## 后半程预告：一个 2026 年的混合架构模型

第 1 天只需要看懂这一节的表和每个术语对应哪一篇，不需要理解机制。

Qwen4-35B-A3B（2026-12-03 发布）的数字来自 Hugging Face 上的 [config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) 和 [模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)，KV 与状态大小和 [单卡 H100 部署分析（arXiv 2612.17856）](https://arxiv.org/abs/2612.17856) 的计算一致：

| 项目 | 值 | 和 Qwen3-8B 比 |
|---|---|---|
| 参数 | 35B 总参数，约 3B 激活；另有 20B n-gram 嵌入、2B MTP（模型卡原文） | 每 token 读的参数少一半多 |
| 层数 | 40 = 10 × (3 层 GDN + 1 层 QSA)（`layer_types`） | 只有 10 层存 KV |
| 模型宽度 D | 2048 | 一半 |
| 词表 V | 248,320 | 更大 |
| QSA 层 | Q 头 16、KV 头 2、d_h 256；索引器每个 query 选 2048 个 token | |
| MoE | 256 个路由专家选 8 个 + 1 个共享专家，专家中间维度 512 | 替换了稠密 MLP |
| 上下文 | 1,048,576 | Qwen3-8B 为 40,960（`max_position_embeddings`） |

每个新术语一句话：

- **Gated DeltaNet（GDN）**：一种线性注意力，每层每个请求只存一个固定大小的状态矩阵、不存 KV，所以显存不随上下文增长。见 [第 13 篇](13-linear-attention-hybrid.md)。
- **QSA**：Qwen 的稀疏注意力，先用一个轻量索引器给历史 token 打分，每个 query 只对选中的 top-k 做注意力。见 [第 12 篇](12-sparse-attention.md)。
- **混合专家（Mixture of Experts，MoE）**：把 MLP 换成很多个小 MLP（专家），每个 token 由路由器挑几个来算，总参数大、每 token 计算小。见 [第 9 篇](09-mixture-of-experts.md)。
- **多 token 预测（Multi-Token Prediction，MTP）**：额外一层预测后面几个 token，推理时当草稿做投机解码。见 [第 4 篇](04-inference-kv-cache.md)。
- **NVFP4**：NVIDIA 的 4 位浮点格式，部署时用来存权重或 KV，字节数约为 bf16 的 1/4。见 [第 16 篇 量化与低精度](16-quantization.md)。
- **n-gram 嵌入**：除了按单个 token 查表，再按相邻 2–3 个 token 的组合查一张 1000 万行的表，在第 2 层加进隐藏状态；查表不做矩阵乘，这张表可以放主机内存。机制就是 [第 2 篇](02-gpt-from-scratch.md) 的嵌入查表，本系列不单独展开。

用同一个 KV 公式算：只有 10 层 QSA 存 KV，$10 \times 2 \times 2 \times 256 \times 2 = 20480$ 字节/token = 20 KiB，和 2612.17856 报告的 20,480 B/token 一致（该报告另算了索引器的 key，bf16 合计约 20.3 MiB/千 token）。GDN 层的状态与长度无关：30 层 × 32 个头 × 128 × 128 × 4 字节（fp32）= 60 MiB 每个请求。脚本输出：

```
== Qwen4-35B-A3B（后半程预告）
  30 层 GDN + 10 层 QSA；QSA 每 token 每层 KV 2048 B，全模型 20480 B/token
    32768 token：QSA KV(bf16)   0.62 GiB，GDN 状态固定 60 MiB
   262144 token：QSA KV(bf16)   5.00 GiB，GDN 状态固定 60 MiB
  1048576 token：QSA KV(bf16)  20.00 GiB，GDN 状态固定 60 MiB
  每层 MoE 专家参数 808M，每 token 只用 28.3M（9/257 个专家）
```

每 token 20 KiB 是 Qwen3-8B（144 KiB）的 1/7.2；2612.17856 中 vLLM 的部署配方用 NVFP4 存 KV，报告每 token 约 5.9 KiB（含索引器 key）。另一个 2026 年模型 DeepSeek-V4-Flash 的 [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json) 走另一条路：43 层，每层 1 个 KV 头、头维度 512，`compress_ratios` 让层交替把每 4 个或每 128 个 token 压成一条 KV（技术报告称为 CSA 与 HCA），并带 128 token 的滑动窗口；256 个路由专家选 6 个。它的 KV 大小放在 [第 11 篇](11-kv-compression.md) 算。

## prefill 与 decode：同一个函数，两种负载

脚本后半部分用一个 2 层、隐藏维度 64 的极小模型跑了一遍生成循环，打印每一步的形状（在 Mac 的 `mps` 设备上）：

```
prefill（一次处理 12 个 token）：
  embedding -> (1, 12, 64)
  layer 0: q (1, 4, 12, 16), k_cache (1, 4, 12, 16), out (1, 12, 64)
  layer 1: q (1, 4, 12, 16), k_cache (1, 4, 12, 16), out (1, 12, 64)
  logits -> (1, 1000)
  embedding -> (1, 1, 64)
  layer 0: q (1, 4, 1, 16), k_cache (1, 4, 13, 16), out (1, 1, 64)
  layer 1: q (1, 4, 1, 16), k_cache (1, 4, 13, 16), out (1, 1, 64)
  logits -> (1, 1000)
  ↑ decode 第 1 步（每次只喂 1 个 token）
生成的 token id： [464, 593, 112, 489, 266] ；最终 KV 长度 17
```

核心循环只有几行：

```python
cache = [None] * L
logits = forward(prompt, cache)              # prefill: prompt [1, 12]，填满 KV 缓存
for step in range(5):                        # decode
    probs = torch.softmax(logits / 0.8, -1)  # [1, V]
    nxt = torch.multinomial(probs, 1)        # [1, 1]
    logits = forward(nxt, cache)             # 只送 1 个新 token，复用 cache 里的 K/V
```

- **prefill**：提示里的 T 个 token 一次送进去，所有矩阵乘法的一个维度是 T（几百到几十万），GPU 算力能吃满。它决定首 token 延迟（Time To First Token，TTFT）。
- **decode**：每步只送 1 个 token，`q` 的长度是 1，但要读全部历史 K/V。矩阵乘法退化成矩阵乘向量，算力闲置、带宽是瓶颈。它决定每个输出 token 的间隔（Time Per Output Token，TPOT）。

为什么能只送 1 个 token？因为模型是因果的（causal）：位置 i 的计算只看位置 ≤ i，过去 token 的 K/V 不会因为新 token 改变，可以缓存。没有 KV 缓存，每步都要把整段重新算一遍。细节见 [推理：prefill、decode 与 KV 缓存](04-inference-kv-cache.md)。

## 训练在哪里不一样

训练用的是同一个前向函数，但有四点不同：

1. **一次处理整段文本，没有 decode 循环**。训练数据是已知的文本，每个位置都知道"正确的下一个 token"，所以 T 个位置的预测一次算完，再把每个位置的预测和正确答案比较，得到一个数，叫损失（loss）。
2. **前向之后还有反向传播（backpropagation）**：算出损失对每个参数的偏导数（梯度），然后优化器（optimizer，例如 AdamW）用梯度更新参数。反向的计算量约是前向的 2 倍，所以训练每个 token 约 $6 \times$ 参数量 FLOPs（推理约 $2 \times$）。优化器还要为每个参数存额外状态，显存需求远大于推理。见 [训练是怎么跑起来的](03-training.md)。
3. **预训练之后还有后训练（post-training）**：先用人工写好的问答做监督微调（Supervised Fine-Tuning，SFT），再用强化学习（Reinforcement Learning，RL）让模型自己生成答案、按奖励打分后更新。RL 阶段里推理和训练交替进行，需要同时有一套推理集群（生成样本）和训练集群，见 [后训练与强化学习](15-post-training-rl.md)。
4. **规模需要很多 GPU**：模型、梯度、优化器状态放不进一张卡，数据量要几周甚至几个月，于是要把数据、张量、流水线、专家切到成百上千张 GPU 上。见 [分布式训练](08-distributed-training.md)。

<div class="callout prod"><strong>生产中怎么做：</strong>推理侧，2026 年主流开源服务系统是 vLLM 和 SGLang：用分页的 KV 缓存（PagedAttention）、连续批处理（continuous batching）、前缀缓存（prefix caching）把多个请求的 decode 合成一个大批次以提高带宽利用率；常见部署还会把 prefill 和 decode 放在不同 GPU 上（分离式部署），并用 FP8 存 KV。训练侧，Megatron-LM 一类框架组合数据并行（Data Parallelism，DP）、张量并行（Tensor Parallelism，TP）、流水线并行（Pipeline Parallelism，PP）和专家并行（Expert Parallelism，EP）。模型结构上，前沿模型已经不是 32 层全注意力：DeepSeek-V4 交错使用压缩稀疏注意力 CSA 与重压缩 HCA，Qwen3.8-Flash-Next 与 Kimi Linear 用线性注意力与全注意力 3:1 混合，目的都是压低长上下文的 KV 和计算。这些在 11–13 篇展开。</div>

## 两周路线图 {#两周路线图}

核心路线：12 个学习日 × 7 小时 = 84 小时。各篇开头写的"全篇约 Y 小时"加起来约 130 小时，核心路线只读下表"必读"列的小节，其余明确列在"跳过（进扩展阅读）"列，课程结束后再补。小节编号和名字与各篇正文标题一致；没有编号的篇目直接写小节标题。

"训练 infra"指预训练/后训练集群、并行策略、kernel（GPU 上执行的一个计算函数，常译"核函数"，本系列直接用 kernel）；"推理 infra"指推理服务、KV 管理、调度。下表已经按"上线排障"的需要排进了推理引擎内部、OOM 排查、检查点与容错、NCCL 排障、hang 排查、回归验证和压测。练习每篇只做标出的 1–2 个核心练习，其余练习进扩展阅读。

| 天 | 读 / 跑代码 / 练习（小时） | 必读 | 跳过（进扩展阅读） | 核心练习 |
|---|---|---|---|---|
| 1 | 3 / 1.5 / 2.5 = 7 | [00 总览](00-overview.md) 全篇（"后半程预告"只看表）2h；[01 线性代数速回](01-linear-algebra-refresher.md) §1–7（含 §6"对矩阵求梯度"）5h | 01 §8 低秩分解（读第 11 篇前再看） | 00 练习 1；01 练习 1–2 |
| 2 | 3 / 2 / 2 = 7 | [01a 机器学习从零开始](01a-ml-basics.md) §1–10 6h（§8 只看结论和图）；[02 从零写一个 GPT](02-gpt-from-scratch.md) §1–2 1h | 02 §2.1 BPE 训练代码细节 | 01a 练习 1–2 |
| 3 | 3 / 2.5 / 1.5 = 7 | 02 §3–9：嵌入与 bigram、自注意力、MLP、残差与 RMSNorm、输出头、参数量、训练循环 | — | 02 练习 1–2 |
| 4 | 3 / 2 / 2 = 7 | [03 训练](03-training.md) §1–4（交叉熵、反向传播、显存账本）、§5.1–5.2、§5.4（SGD→AdamW 与实测）、§6.1–6.2（预热衰减、梯度裁剪）、§7 混合精度、§8 只看现象清单、§9 6ND | 03 §5.3 Muon、§6.3 μP 与超参数 scaling、§10 预训练数据流水线 | 03 练习 1–2 |
| 5 | 3 / 2 / 2 = 7 | [04 推理](04-inference-kv-cache.md) §1–6 4h；[05 GPU 性能模型](05-gpu-performance-model.md) §1–5、§7 3h | 04 §7 权重量化（第 16 篇细讲）；05 §6 Mac 实测 | 04 练习 1；05 练习 1 |
| 6 | 3 / 2 / 2 = 7 | [06 FlashAttention](06-flashattention.md)"朴素注意力""在线 softmax""FlashAttention 前向"2.5h；[17 性能分析](17-profiling-debugging-eval.md) §1–4（先估算、torch.profiler、Nsight、显存账本与 OOM）2.5h；[07 推理服务系统](07-serving-systems.md)"先算账""朴素做法浪费在哪里""PagedAttention"2h | 06"反向""实测""Triton 与 torch.compile""FA2→FA4""Flash-Decoding" | 06 练习 1；17 练习 1 |
| 7 | 3.5 / 2 / 1.5 = 7 | 07 其余全部："连续批处理"（含 V1 调度器、chunked prefill、抢占、模拟器实测）、"前缀缓存"、"单机放不下：分离与分层"、"推理引擎内部"（其中"MoE 推理：DP 注意力 + EP"留到第 9 天读完 09 再看）、"推理显存账本与 OOM 排查"、"上线还需要什么" | "MoE 推理：DP 注意力 + EP"（第 9 天补） | 07 练习 1–2 |
| 8 | 3 / 2 / 2 = 7 | [08 分布式训练](08-distributed-training.md) §1–9（§2 含"NCCL 层：算法、拓扑与排障"）、§11 检查点与容错、§12 MFU | 08 §10 70B 布局算例 | 08 练习 1–2 |
| 9 | 3 / 2 / 2 = 7 | [09 混合专家](09-mixture-of-experts.md) §1–6、§8 3.5h；17 §5–9（NaN 与 loss 尖峰、hang、回归验证、评测基础、服务压测）3.5h | 09 §7 grouped GEMM | 09 练习 1；17 练习 2 |
| 10 | 3 / 2 / 2 = 7 | [10 位置编码与长上下文](10-positional-encoding-long-context.md) §1–7 3h；[11 KV 压缩](11-kv-compression.md) §1、§3 MLA、§4 CSA/HCA、§6 横向对比 4h | 10 §8–9；11 §2 MHA→MQA→GQA 背景（02 已讲 GQA）、§5 KV 量化（第 16 篇 §6 覆盖） | 10 练习 1；11 练习 1 |
| 11 | 3 / 2 / 2 = 7 | [12 稀疏注意力](12-sparse-attention.md)"先回到一个 query""两个维度""五个方案放在一起"1h；[13 线性注意力](13-linear-attention-hybrid.md)从"从 softmax 注意力到一个 d×d 的状态"到"serving 时的变化"3h；[16 量化与低精度](16-quantization.md) §1–8 3h（§7 用到第 9–10 天的 MoE/MLA 背景） | 12 其余小节（生产主线各方案细节、免训练方法、Quest/MoBA 动手）；13"DeltaNet 的分块形式：从递推到 WY 表示" | 13 练习 1；16 练习 1 |
| 12 | 3 / 2 / 2 = 7 | [15 后训练与强化学习](15-post-training-rl.md) §1–2、§4.0–4.2、§5.1–5.3 2h；[14 怎么读一篇新论文](14-reading-papers.md)检查清单 + 案例一 2h；[18 综合项目](18-capstone.md) 3h：阶段 0 起点、阶段 1 KV 缓存、阶段 2 GQA 自己做，阶段 3 分页 KV + 连续批处理 + chunked prefill 与阶段 4 前缀缓存读参考解答，阶段 5 roofline 预测自己做，阶段 6 一页纸论文评估用 14 的清单写 | 15 §3、§4.3–4.4、§5.4–5.5、§6–7；14 案例二与小实验 | 15 练习 1；18 阶段 6 |

合计：读 36.5 小时、跑代码 24 小时、练习 23.5 小时，共 84 小时。没有机器学习基础的话，第 2 天的 01a 比第 1 天的 01 更重要；01 卡住时先跳过，遇到再查。

先后依赖：第 17 篇拆成两段，§1–4 主要用到第 05–06 篇（提到 FSDP/NCCL、MoE 的两三处有一句话解释，第 8–9 天读完 08、09 再回看），放第 6 天；§5–9 用到第 08 篇的 FSDP、all-reduce、NCCL、MFU 和第 09 篇的 MoE，放第 9 天（先读完 09 再读 17）。第 16 篇 §7（DeepSeek-V3 FP8 训练）和文中提到的 MoE、MLA 依赖第 9–10 天，所以 16 放在第 11 天。

**第 12 天之后（可选，1–2 小时，需要租一张 H100）：起 vLLM、压测、采 nsys。** 把第 07 篇和第 17 篇 §3、§9 在真机上走一遍。命令按 vLLM 官方文档 [Profiling vLLM](https://docs.vllm.ai/en/latest/contributing/profiling.html) 与 [vllm bench serve](https://docs.vllm.ai/en/latest/cli/bench/serve.html) 写，我们没有在 H100 上跑过，下面说的"看什么"不是我们的实测数字：

```bash
# 1. 起服务（另开一个终端），日志里看 KV 缓存能放多少 token
vllm serve Qwen/Qwen3-8B --max-model-len 8192

# 2. 压测：随机数据，输入 1024、输出 256 token，每秒 4 个请求，泊松到达
vllm bench serve --model Qwen/Qwen3-8B --dataset-name random \
  --random-input-len 1024 --random-output-len 256 \
  --num-prompts 200 --request-rate 4 --save-result

# 3. 采 nsys：服务端前缀 nsys，客户端带 --profile，只发几个请求
VLLM_WORKER_MULTIPROC_METHOD=spawn nsys profile \
  --trace-fork-before-exec=true --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end repeat \
  vllm serve Qwen/Qwen3-8B --profiler-config.profiler cuda
vllm bench serve --model Qwen/Qwen3-8B --dataset-name random --profile --num-prompts 2
# 停掉服务后：
nsys stats <生成的 .nsys-rep 文件>
```

看什么：启动日志里的 KV 缓存容量（token 数），用本篇 144 KiB/token 反推是否吻合（第 07 篇"推理显存账本"）；压测输出里的请求吞吐、输出 token 吞吐、TTFT 与 TPOT 的均值/中位数/P99，把 `--request-rate` 从 1 调到 16，看 TTFT P99 从哪一档开始陡增（第 17 篇 §9）；`nsys stats` 的 GPU kernel 汇总表里，GEMM kernel 应占大头，再找注意力、RMSNorm、激活函数 kernel 的占比（第 17 篇 §3）。

**扩展阅读路线**（核心路线放不下，约 45 小时，按需挑）：

- 上表"跳过"列的全部小节，以及各篇未列为核心的练习；
- 第 15 篇列出的 DeepSeekMath §4.1、DeepSeek-R1 §2 与附录 B.1、DAPO §3、GSPO §4–5 原文（约 4 小时）；
- 第 08 篇推荐的 DeepSeek-V3 技术报告 §3；
- 第 14 篇：按清单自选 2–3 篇新论文写评估（约 3 小时）；
- 第 06 篇的 Triton kernel 与第 07 篇的分离式部署，需要 NVIDIA GPU 才能实测的部分；
- 外部教程：Karpathy [nanoGPT](https://github.com/karpathy/nanoGPT) / [nanochat](https://github.com/karpathy/nanochat)、Stanford CS336、Hugging Face [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)。

**全部文章**（编号顺序；括号里是在请求路径上的位置）：

- [00 总览](00-overview.md)（全局）
- [01 线性代数速回](01-linear-algebra-refresher.md)（所有张量运算）
- [01a 机器学习从零开始](01a-ml-basics.md)（参数、损失、梯度下降、嵌入）
- [02 从零写一个 GPT](02-gpt-from-scratch.md)（嵌入、注意力、MLP、残差、归一化）
- [03 训练是怎么跑起来的](03-training.md)（反向传播、优化器、混合精度）
- [04 推理：prefill、decode、KV 缓存、采样与投机解码](04-inference-kv-cache.md)（生成循环）
- [05 GPU 性能模型](05-gpu-performance-model.md)（每一步是算力受限还是带宽受限）
- [06 FlashAttention](06-flashattention.md)（注意力 kernel）
- [07 推理服务系统](07-serving-systems.md)（循环外面：调度、批处理、KV 管理）
- [08 分布式训练](08-distributed-training.md)（把训练切到多卡）
- [09 混合专家](09-mixture-of-experts.md)（MLP 换成专家）
- [10 位置编码与长上下文](10-positional-encoding-long-context.md)（注意力里的位置）
- [11 KV 压缩](11-kv-compression.md)（KV 的大小）
- [12 稀疏注意力](12-sparse-attention.md)（只读一部分 KV）
- [13 线性注意力与混合架构](13-linear-attention-hybrid.md)（不存 KV 的层）
- [14 怎么读一篇新论文](14-reading-papers.md)（把新论文放回这张图）
- [15 后训练与强化学习](15-post-training-rl.md)（SFT、GRPO、rollout 与训练交替）
- [16 量化与低精度](16-quantization.md)（权重、激活、KV 用几位存）
- [17 性能分析、调试、显存排查与评测](17-profiling-debugging-eval.md)（怎么量、怎么查、怎么评）
- [18 综合项目](18-capstone.md)（把前面的东西串成一个可运行的系统）

## 符号表 {#符号表}

全系列统一用下面的符号和约定。各篇引用论文公式时如果写法不同，会在原处注明。

| 符号 | 含义 | Qwen3-8B 的值 |
|---|---|---|
| B | 批大小（batch size），一次前向里的序列数 | — |
| T | 序列长度，或这一步送进模型的 token 数（decode 时为 1） | — |
| D | 模型宽度（hidden size，`hidden_size`） | 4096 |
| d_h | 头维度（head_dim） | 128 |
| H | Query 头数（`num_attention_heads`） | 32 |
| H_kv | KV 头数（`num_key_value_heads`）；H_kv < H 即 GQA | 8 |
| L | 层数（`num_hidden_layers`）；L_attn 为其中存 KV 的层数 | 36 |
| V | 词表大小（`vocab_size`） | 151,936 |
| ff | FFN（MLP）中间维度（`intermediate_size`；MoE 里是每个专家的 `moe_intermediate_size`） | 12288 |
| E | 路由专家数（`num_experts`） | —（稠密模型） |
| τ | 采样温度 | — |
| b | 每元素字节数（fp32 4、bf16 2、FP8 1、FP4 0.5） | — |

约定：

- **行向量写法**：激活是行向量，线性层写成 $y = xW$，$W$ 形状 `[in, out]`。论文和 PyTorch `nn.Linear.weight` 用列向量写法，$W$ 形状 `[out, in]`，见 [01 篇第 2 节](01-linear-algebra-refresher.md)。
- **每 token KV 字节** $= L_{attn} \times 2 \times H_{kv} \times d_h \times b$（推导见 [第 4 篇](04-inference-kv-cache.md)）。MLA、CSA/HCA 等压缩方案存的不是这种 K/V，各自的公式在 [第 11 篇](11-kv-compression.md)。

## 读论文时怎么定位

几乎所有 LLM 系统论文都能放进上面交互图里的某一格：改分词或嵌入的很少；改注意力的最多（稀疏、线性、KV 压缩、kernel）；改 MLP 的主要是 MoE；改采样的是投机解码等；改"循环外面"的是服务系统；改模型怎么学的是训练与后训练；改"每个数用几位存"的是量化。先问"它改哪一格、需不需要重新训练"，再问"它省的是 prefill 的算力还是 decode 的带宽"，就能判断它对哪类负载有用。完整清单在 [第 14 篇](14-reading-papers.md)。

## 动手练习

**练习 1：手算 Llama-3.1-8B 的每 token KV。** 从 Hugging Face 读 [Llama-3.1-8B](https://huggingface.co/NousResearch/Meta-Llama-3.1-8B/blob/main/config.json) 的 config.json，用 KV 公式手算每 token KV，再和脚本输出对照；然后假设它没有 GQA（`num_key_value_heads` = `num_attention_heads` = 32）重算。**预期：**32 × 2 × 8 × 128 × 2 = 131072 B = 128 KiB（与脚本一致，精确值）；无 GQA 时 ×4 = 512 KiB。

<details markdown="1"><summary>参考解答</summary>

config 里 `num_hidden_layers=32`、`num_key_value_heads=8`、`head_dim` 未显式给出，等于 `hidden_size / num_attention_heads = 4096/32 = 128`。$32 \times 2 \times 8 \times 128 \times 2 = 131072$。把 $H_{kv}$ 换成 32：$131072 \times 4 = 524288$ B = 512 KiB，128K 上下文就要 64 GiB。

</details>

**练习 2：Qwen4-35B-A3B 单卡能放几个 32K 请求。** 2612.17856 报告 Qwen4-35B-A3B 在 H100 上 GPU 只放 39.7 GB 权重（n-gram 表放主机内存）。假设剩 40 GiB 给缓存，bf16 KV、每请求 32K token，能放几个请求？**预期：**58 个（精确整除结果）。

<details markdown="1"><summary>参考解答</summary>

每请求 KV：$20480 \times 32768 = 0.625$ GiB；GDN 状态 60 MiB = 0.0586 GiB；合计 0.6836 GiB。$\lfloor 40 / 0.6836 \rfloor = 58$。换成 NVFP4 KV 后 KV 降到约 1/4，固定的 60 MiB 状态占比变大——短请求多时受状态限制，长请求受 KV 限制，这正是报告里的结论。

</details>

**练习 3：不用 KV 缓存的 decode。** 用 `python 00_model_shapes.py --no-cache` 让 decode 不用缓存（每步把整段重新 forward），看每步 `q` 的形状。**预期：**第 k 步 `q` 长度是 12+k（13、14、…、17）；生成的 token id 与用缓存时完全相同 `[464, 593, 112, 489, 266]`（同一随机种子）。

<details markdown="1"><summary>参考解答</summary>

脚本里 `--no-cache` 分支每步把 `prompt + 已生成 token` 拼起来、清空 cache 再 forward。真实输出（Mac `mps`）：

```
  无缓存 decode 第 1 步：q 长度 13，注意力打分矩阵 13x13
  无缓存 decode 第 2 步：q 长度 14，注意力打分矩阵 14x14
  无缓存 decode 第 3 步：q 长度 15，注意力打分矩阵 15x15
  无缓存 decode 第 4 步：q 长度 16，注意力打分矩阵 16x16
  无缓存 decode 第 5 步：q 长度 17，注意力打分矩阵 17x17
生成的 token id： [464, 593, 112, 489, 266] ；最终 KV 长度 17
```

结果相同，说明 KV 缓存只是省计算、不改变数学；第 k 步的注意力打分是 $(12+k)^2$ 个，生成 n 个 token 总量按 $n^3$ 量级增长，而有缓存时每步只有 $12+k$ 个。

</details>

## 自检：你现在应该能

- 拿到任一稠密模型的 config.json，写出嵌入、Q/K/V 投影、MLP、输出头的权重形状（例：Qwen3-8B 的 W_k 是 `[4096, 1024]`）。
- 用 $L_{attn} \times 2 \times H_{kv} \times d_h \times b$ 算出每 token KV，并说出 Qwen3-8B 存 128K token 要 18 GiB。
- 说出 prefill 和 decode 时 q 的形状差别，以及为什么 decode 受带宽限制。
- 说出 GDN、QSA、MoE、MTP、NVFP4 各在哪一篇讲、各自省的是什么。
- 说出训练和推理在哪四点不一样。

## 延伸阅读

- Jay Alammar，[The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)：本篇讲解顺序的来源，图示丰富。
- Andrej Karpathy，[nanoGPT](https://github.com/karpathy/nanoGPT)（作者已标注它为旧仓库，新版是 [nanochat](https://github.com/karpathy/nanochat)）：约 300 行的模型与训练循环。
- [Qwen3-8B config.json](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)、[Llama-3.1-8B config.json](https://huggingface.co/NousResearch/Meta-Llama-3.1-8B/blob/main/config.json)。
- [Qwen4-35B-A3B 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)；[Qwen4-35B-A3B on One H100（arXiv 2612.17856）](https://arxiv.org/abs/2612.17856)：内存模型与 vLLM/SGLang/llama.cpp 实测。
