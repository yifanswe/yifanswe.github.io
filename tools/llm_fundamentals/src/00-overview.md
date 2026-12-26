---
title: 总览：一个请求从文本到输出经过什么
desc: 跟着一个请求走完分词、嵌入、40 层混合注意力与 MoE、logits、采样，用 Qwen4-35B-A3B 的真实形状，并给出一个月学习路线。
date: 2026/12/26
---

## 这一篇解决什么问题

你在推理服务里发出一个请求 `"The capital of France is"`，几十毫秒后流式收到 `" Paris"`。这一篇把中间发生的每一步列出来：每一步的输入输出是什么张量、形状多大、花的是算力还是显存带宽，以及这个系列的哪一篇细讲它。

读完你能：

- 画出大语言模型（Large Language Model，LLM）一次前向计算的完整数据流，并标出每一步的张量形状；
- 说清 prefill（处理提示）和 decode（逐个生成）为什么是两种完全不同的负载；
- 用 `config.json` 算出一个 2026 年混合架构模型每个 token 占多少 KV 缓存；
- 知道训练和推理在哪里分叉，以及训练 infra、推理 infra 两个方向各该重点读哪几篇。

预计用时：约 3 小时（阅读 1.5 小时，跑代码和练习 1.5 小时）。整个系列约 20 个学习日、每天 6 小时。

本篇的讲解顺序参考了 Jay Alammar 的 [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)：先把模型当黑盒看"输入一串 token、输出下一个 token"，再打开看一层里的注意力和全连接网络，最后看逐个 token 生成的循环。区别是这里一律用张量形状和真实数字代替插图里的示意。

## 先看黑盒：语言模型只做一件事

语言模型（language model）的接口只有一个：输入一串整数（token id），输出"下一个 token 是词表里每个词"的分数。生成一段话，就是反复调用这个接口：把输出抽样成一个 token，拼到输入末尾，再调用一次。

所以"模型"本身是一个确定的函数，没有状态；所有"生成"的行为都在外面那个循环里。推理服务系统做的大部分工作——KV 缓存、批处理、调度——都是为了让这个循环跑得更便宜。

## 一次请求的完整路径

下面的交互图是本篇的主线。点击每个阶段，能看到 Qwen4-35B-A3B（下一节介绍）在这一步的张量形状，以及哪篇文章细讲它。切换 prefill / decode 可以看到同一个模型在两个阶段的形状差别。

<div class="viz" id="viz-00-pipeline"></div>
<script src="/llm-fundamentals/assets/00-pipeline.js"></script>

逐步说明（形状里 `B` 是批大小，`T` 是这一步送进模型的 token 数，`D` 是隐藏维度）：

1. **分词（tokenization）**：分词器（tokenizer）把字符串切成子词，再查表得到整数。常见算法是字节对编码（Byte Pair Encoding，BPE）。Qwen4-35B-A3B 的词表有 248,320 个条目（Llama-3.1 是 128,256）。输出是 `[T]` 个整数。这一步在 CPU 上做，开销可以忽略。
2. **词嵌入（embedding）**：一个形状 `[vocab, D]` 的矩阵，用 token id 当行号取出对应行。输出 `[B, T, D]`。这一步没有乘法，只是按索引取数。
3. **N 个 Transformer 层**：每层两个子模块，输入输出形状都是 `[B, T, D]`，所以可以一层层叠：
   - **注意力（attention）**：让每个位置从前面所有位置收集信息。它为每个 token 算出 Query、Key、Value 三个向量；Key 和 Value 会被保存下来，这就是键值缓存（Key-Value Cache，KV Cache）。细节见 [从零写一个 GPT](02-gpt-from-scratch.md)。
   - **多层感知机（Multi-Layer Perceptron，MLP）**：对每个位置独立做"升维—非线性—降维"，位置之间不交换信息。模型的大部分参数在这里。
   - 每个子模块外面套着残差连接（residual connection，把输入加回输出）和归一化（normalization），保证几十层叠起来能训练。
4. **输出头（LM head）**：取最后一个位置的向量 `[B, D]`，乘以 `[D, vocab]` 的矩阵，得到每个词的分数 logits `[B, vocab]`。
5. **采样（sampling）**：把 logits 除以温度后做 softmax 变成概率，按概率抽一个 token。温度和 softmax 在 [线性代数速回](01-linear-algebra-refresher.md#softmax) 里有交互图。

## 一个 2026 年的真实模型：Qwen4-35B-A3B

主例用 2026-12-03 发布的 Qwen4-35B-A3B。下面的数字来自它在 Hugging Face 上的 [config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) 和 [模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)，KV 与状态大小和 [单卡 H100 部署分析（arXiv 2612.17856）](https://arxiv.org/abs/2612.17856) 的计算一致。

| 项目 | 值 | 说明 |
|---|---|---|
| 参数 | 35B 总参数，约 3B 激活；另有 20B n-gram 嵌入、2B MTP | 模型卡原文 |
| 层数 | 40 = 10 × (3 层 Gated DeltaNet + 1 层 QSA) | `layer_types` |
| 隐藏维度 D | 2048 | `hidden_size` |
| 词表 | 248,320 | `vocab_size` |
| Gated DeltaNet 层（30 层） | V 头 32、QK 头 16，头维度 128 | 线性注意力，存固定大小状态，不存 KV |
| QSA 层（10 层） | Q 头 16、KV 头 2、头维度 256；索引器选 2048 个 token | 唯一存 KV 的层 |
| MoE | 256 个路由专家选 8 个 + 1 个共享专家，专家中间维度 512 | 每层都是 MoE |
| 上下文 | 1,048,576 | `max_position_embeddings` |

这个模型和"教科书 Transformer"的差别正好是这个系列后半部分的内容：注意力层 3/4 是线性注意力（[第 13 篇](13-linear-attention-hybrid.md)），剩下 1/4 是稀疏注意力（[第 12 篇](12-sparse-attention.md)），MLP 换成了混合专家（Mixture of Experts，MoE，[第 9 篇](09-mixture-of-experts.md)），还带一个多 token 预测（Multi-Token Prediction，MTP）头用于投机解码（[第 4 篇](04-inference-kv-cache.md)）。Query 头比 KV 头多（16 对 2），叫分组查询注意力（Grouped-Query Attention，GQA），见 [第 11 篇](11-kv-compression.md)。

**每个 token 占多少 KV 缓存**。存 KV 的层里，每层存 K 和 V 两份，每份 `kv_heads × head_dim` 个数：

$$\text{KV 字节/token} = 2 \times N_{attn} \times n_{kv} \times d_{head} \times b$$

$N_{attn}$ 是存 KV 的层数，$n_{kv}$ 是 KV 头数，$d_{head}$ 是头维度，$b$ 是每个数的字节数（bf16 为 2）。Qwen4-35B-A3B：$2 \times 10 \times 2 \times 256 \times 2 = 20480$ 字节，和 2612.17856 报告的 20,480 B/token 一致（该报告另算了索引器的 key，bf16 合计约 20.3 MiB/千 token）。线性注意力层的状态与长度无关：30 层 × 32 个头 × 128 × 128 × 4 字节（fp32）= 60 MiB 每个请求。

运行 [00_model_shapes.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/00_model_shapes.py) 的真实输出（同时算了传统稠密模型 Llama-3.1-8B 作对照，config 读自公开镜像 [NousResearch/Meta-Llama-3.1-8B](https://huggingface.co/NousResearch/Meta-Llama-3.1-8B/blob/main/config.json)；还打印了 Qwen3-8B）：

```
== Qwen4-35B-A3B（主例）
  30 层 GDN + 10 层 QSA；QSA 每 token 每层 KV 2048 B，全模型 20480 B/token
    32768 token：QSA KV(bf16)   0.62 GiB，GDN 状态固定 60 MiB
   262144 token：QSA KV(bf16)   5.00 GiB，GDN 状态固定 60 MiB
  1048576 token：QSA KV(bf16)  20.00 GiB，GDN 状态固定 60 MiB
  每层 MoE 专家参数 808M，每 token 只用 28.3M（9/257 个专家）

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

从这两组数字能读出整个系列的动机：

- 2024 年的稠密模型 Llama-3.1-8B（32 层全注意力、8 个 KV 头）每 token 128 KiB，128K 上下文就要 16 GiB KV，和 bf16 权重（约 16 GB）一样大，每个并发请求再加一份。
- Qwen4-35B-A3B 每 token 20 KiB（bf16），是它的 1/6.4；1M token 共 20 GiB。2612.17856 中 vLLM 的 Qwen4 部署配方用 NVFP4 存 KV，报告每 token 约 5.9 KiB（含索引器 key）。
- decode 每生成一个 token，都要从显存读一遍激活的权重和该请求的 KV，计算量却很小。读数据的时间远大于算的时间，decode 受显存带宽限制，见 [GPU 性能模型](05-gpu-performance-model.md)。MoE 让每 token 只读约 3B 激活参数，而不是 35B。

另一个 2026 年前沿模型 DeepSeek-V4-Flash 的 [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json) 走的是另一条路：43 层，每层 1 个 KV 头、头维度 512，`compress_ratios` 让层交替把每 4 个或每 128 个 token 压成一条 KV（技术报告称为 CSA 与 HCA），并带 128 token 的滑动窗口；256 个路由专家选 6 个。KV 大小的计算放在 [第 11 篇](11-kv-compression.md)。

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

<div class="callout prod"><strong>生产中怎么做：</strong>推理侧，2026 年主流开源服务系统是 vLLM 和 SGLang：用分页的 KV 缓存（PagedAttention）、连续批处理（continuous batching）、前缀缓存（prefix caching）把多个请求的 decode 合成一个大批次以提高带宽利用率；常见部署还会把 prefill 和 decode 放在不同 GPU 上（分离式部署），并用 FP8 存 KV。训练侧，Megatron-LM 一类框架组合数据并行、张量并行、流水线并行和专家并行。模型结构上，前沿模型已经不是 32 层全注意力：DeepSeek-V4 交错使用压缩稀疏注意力 CSA 与重压缩 HCA，Qwen3.8-Flash-Next 与 Kimi Linear 用线性注意力与全注意力 3:1 混合，目的都是压低长上下文的 KV 和计算。这些在 11–13 篇展开。</div>

## 四周路线图：哪篇讲哪一段，哪个方向需要它

按四周、每周 5 个学习日、每天 6 小时安排（共约 120 小时，各篇开头的预计用时加起来约 125 小时）：第 1 周基础与单卡模型（第 1–5 天），第 2 周推理与性能（第 6–10 天），第 3 周服务、分布式、MoE 与 KV 大小（第 11–15 天），第 4 周前沿注意力、后训练与读论文（第 16–20 天）。"训练 infra"指预训练/后训练集群、并行策略、kernel；"推理 infra"指推理服务、KV 管理、调度。

| 天 | 文章 | 对应请求路径上的哪一段 | 训练 infra | 推理 infra |
|---|---|---|---|---|
| 1 | [00 总览](00-overview.md)、[01 线性代数速回](01-linear-algebra-refresher.md) | 全局；所有张量运算 | 必读 | 必读 |
| 2 | [01a 机器学习从零开始](01a-ml-basics.md) | 参数、损失、梯度下降、神经网络 | 必读 | 必读 |
| 3–4 | [02 从零写一个 GPT](02-gpt-from-scratch.md) | 嵌入、注意力、MLP、残差、归一化 | 必读 | 必读 |
| 5–6 | [03 训练](03-training.md) | 损失、反向传播、优化器、混合精度 | 必读 | 了解 |
| 7 | [04 推理](04-inference-kv-cache.md) | prefill/decode、采样、KV、投机解码 | 了解 | 必读 |
| 8 | [05 GPU 性能模型](05-gpu-performance-model.md) | 每一步是算力受限还是带宽受限 | 必读 | 必读 |
| 9–10 | [06 FlashAttention](06-flashattention.md) | 注意力 kernel（含动手实现分块注意力） | 必读 | 必读 |
| 11–12 | [07 推理服务系统](07-serving-systems.md) | 循环外面：调度、批处理、KV 管理 | 了解 | 必读 |
| 13 | [08 分布式训练](08-distributed-training.md) | 把训练切到多卡 | 必读 | 了解张量/专家并行 |
| 14 | [09 混合专家](09-mixture-of-experts.md) | MLP 换成专家 | 必读 | 必读 |
| 15 | [10 位置编码与长上下文](10-positional-encoding-long-context.md)、[11 KV 压缩](11-kv-compression.md) | 注意力里的位置；KV 的大小 | 了解 | 必读 |
| 16–17 | [12 稀疏注意力](12-sparse-attention.md)、[13 线性注意力与混合架构](13-linear-attention-hybrid.md) | 2026 年长上下文注意力（Qwen4 的 QSA 与 GDN） | 必读 | 必读 |
| 18–19 | [15 后训练与强化学习](15-post-training-rl.md) | SFT、GRPO，rollout 与训练交替 | 必读 | 必读（rollout 就是推理） |
| 20 | [14 怎么读一篇新论文](14-reading-papers.md) | 把新论文放回这张图；用两个完整案例练习，再自选 2–3 篇新论文按清单写评估（自选部分可在课程结束后继续） | 必读 | 必读 |

第 1、13、15 天的量略超 6 小时：01 里暂时用不到的部分可以遇到再查。

每天一半时间读正文和推导，一半跑代码和做练习。本系列共 17 篇；评测方法、编译器（torch.compile、Triton）和集群可靠性没有单独成篇，只在相关文章里顺带提到。没有机器学习基础的话，第 2 天的 01a 比 01 更重要；01 里暂时用不到的部分可以遇到再查。

## 读论文时怎么定位

几乎所有 LLM 系统论文都能放进上面的交互图里的某一格：改分词或嵌入的很少；改注意力的最多（稀疏、线性、KV 压缩、kernel）；改 MLP 的主要是 MoE；改采样的是投机解码等；改"循环外面"的是服务系统；改模型怎么学的是训练与后训练。先问"它改哪一格、需不需要重新训练"，再问"它省的是 prefill 的算力还是 decode 的带宽"，就能判断它对哪类负载有用。完整清单在 [第 14 篇](14-reading-papers.md)。

## 动手练习

1. 从 Hugging Face 读任一模型的 config.json（例如 [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)），加进 `00_model_shapes.py` 算每 token KV。**预期**：Qwen3-8B 是 36 层全注意力、8 个 KV 头，脚本输出 144 KiB/token；若 `num_key_value_heads` 等于 `num_attention_heads`（没有 GQA），会再大 4 倍。
2. 2612.17856 报告 Qwen4-35B-A3B 在 H100 上 GPU 只放 39.7 GB 权重（n-gram 表放主机内存）。假设剩 40 GiB 给缓存，bf16 KV、每请求 32K token，能放几个请求？**预期**：每请求 KV 0.625 GiB + GDN 状态 60 MiB ≈ 0.68 GiB，约 58 个；换成 NVFP4 KV 后状态占比变大——短请求多时受状态限制，长请求受 KV 限制，这正是报告里的结论。
3. 在脚本里把 decode 改成不用缓存（每步把整段重新 forward），打印每步 `q` 的形状。**预期**：第 k 步 `q` 长度是 12+k，总计算量按序列长度平方增长。

## 延伸阅读

- Jay Alammar，[The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)：本篇讲解顺序的来源，图示丰富。
- Andrej Karpathy，[nanoGPT](https://github.com/karpathy/nanoGPT)（作者已标注它为旧仓库，新版是 [nanochat](https://github.com/karpathy/nanochat)）：约 300 行的模型与训练循环。
- [Qwen4-35B-A3B 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)；[Qwen4-35B-A3B on One H100（arXiv 2612.17856）](https://arxiv.org/abs/2612.17856)：内存模型与 vLLM/SGLang/llama.cpp 实测。
- [Llama-3.1-8B config.json](https://huggingface.co/NousResearch/Meta-Llama-3.1-8B/blob/main/config.json)、[Qwen3-8B config.json](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)。
