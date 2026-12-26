---
title: 推理服务系统：PagedAttention、连续批处理与前缀缓存
desc: 推理引擎怎么管理 KV 缓存显存、怎么组批、怎么复用前缀：块表、写时复制、token 预算调度、chunked prefill、抢占、前缀缓存、PD 分离、KV 分层存储；对照 vLLM V1 与 SGLang 的真实架构，附可运行的调度模拟器。
date: 2026/12/26
---

## 这一篇解决什么问题

一张 GPU 能同时服务多少个请求，几乎完全由 KV 缓存（Key-Value Cache，见 [推理：prefill、decode 与 KV 缓存](04-inference-kv-cache.md)）能放下多少 token 决定。解码（decode）阶段每步都要把全部权重从显存读一遍，批次越大，这次读取被越多请求分摊，吞吐越高（见 [GPU 性能模型](05-gpu-performance-model.md)）。所以推理服务系统的核心问题是一个显存分配和调度问题：怎样让 KV 缓存里每个字节都存着有用的 token，怎样让每一步 GPU 都有足够多的活。

本篇按今天的主流实现（vLLM V1、SGLang）讲：

- KV 缓存怎么按块分配（PagedAttention 的块表），为什么这样几乎没有浪费；
- 调度器每一步怎么决定跑哪些请求（连续批处理、token 预算、chunked prefill、抢占）；
- 前缀缓存怎么找到可复用的块（vLLM 的块哈希，SGLang 的基数树）；
- 单机放不下时怎么扩展（prefill/decode 分离，KV 卸载到 CPU/SSD）；
- 生产数据：真实负载里前缀到底能复用多少；
- 推理引擎内部：一个请求在 vLLM V1 里经过哪些进程、哪些源文件；model runner 怎么准备输入、怎么按批大小分桶捕获 CUDA graph；PD 分离怎么传 KV；MoE 模型怎么用 DP 注意力 + EP；
- 显存账本：权重、KV/状态池、激活、CUDA graph、碎片各占多少，OOM 和频繁抢占时先看哪几个参数；
- 上线必备：OpenAI 兼容接口、结构化输出、多 LoRA、KV 感知路由。

读完你能读懂 vLLM / SGLang 的调度和 KV 管理代码，能估算一个模型在一张卡上能并发多少请求，能排查推理服务的 OOM 和抢占，并能判断一篇推理系统论文改的是哪一层。

**预计用时：** 全篇约 6 小时（阅读 3.5 + 动手 2.5）；两周核心路线只读其中一部分，见 [00 篇路线图](00-overview.md)。

讲解顺序参考 vLLM 官方博客 Aleksa Gordić 的 [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://vllm.ai/blog/2025-09-05-anatomy-of-vllm)：先看引擎的一次 `step()`（调度 → 前向 → 后处理），再在这个循环上逐个加功能。没有机器学习背景的读者，先读 [机器学习从零开始](01a-ml-basics.md) 和 [总览](00-overview.md)。

## 先算账：一个请求占多少 KV

每个 token 在每个有 KV 缓存的层里存一个 K 向量和一个 V 向量。全系列统一用这个公式（推导见 [第 04 篇 KV 缓存一节](04-inference-kv-cache.md)）：

$$
\text{每 token KV 字节} = L_{\text{attn}} \times 2 \times H_{kv} \times d_h \times b
$$

- $L_{\text{attn}}$：有 KV 缓存的注意力层数（混合模型里线性注意力层不算）；
- 2：K 和 V 各一份；$H_{kv}$：KV 头数；$d_h$：每个头的维度（head_dim）；$b$：每元素字节（BF16 为 2，FP8 为 1）。

混合架构还有第二种内存：**递归状态**（recurrent state）。Gated DeltaNet（GDN）这类线性注意力层不存每个 token 的 K/V，而是每层、每个头维护一个 $[d_k, d_v]$ 的矩阵 $S$，每来一个 token 就用这个 token 的 $k, v$ 原地更新一次 $S$，读取时用 $q$ 乘 $S$。这个矩阵的大小只取决于头数和头维度，与序列长度无关：1 个 token 和 100 万个 token 占的字节数一样。Qwen4-35B-A3B 有 30 层 GDN、每层 32 个 V 头、$d_k = d_v = 128$，状态按 FP32 存（config.json 里 `mamba_ssm_dtype: float32`），所以每条序列固定占 $30 \times 32 \times 128 \times 128 \times 4\ \text{B} = 62{,}914{,}560\ \text{B} = 60\ \text{MiB}$。状态怎么更新、为什么能代替 KV，见 [第 13 篇](13-linear-attention-hybrid.md)。

两个例子（Qwen4 数字来自部署分析论文 [arXiv 2612.17856](https://arxiv.org/abs/2612.17856) 第 2 节和第 5.1 节）：

| 模型 | $L_{\text{attn}}$ | $H_{kv} \times d_h$ | 每 token KV | 每条序列的固定状态 |
|---|---|---|---|---|
| Qwen4-35B-A3B（2026-12） | 40 层里 10 层 QSA 稀疏注意力；30 层 GDN 无 KV | 2 × 256 | BF16：10×2×2×256×2 = **20,480 B**（20 KiB）；含 QSA 索引器的压缩键（每 4 token 一条 128 维 FP8 键，每层 32 B/token）时 20,800 B，即论文表 1 的每 1K token 20.3 MiB；NVFP4（含 FP8 索引器键）：6,080 B ≈ 5.9 KiB | GDN 递归状态 FP32 60 MiB（BF16 存则 30 MiB） |
| Llama-3.1-8B（对照） | 32 | 8 × 128 | BF16：32×2×8×128×2 = 131,072 B（128 KiB） | 无 |

Qwen4 每 token 的 KV 只有 Llama-3.1-8B 的 1/6.4（BF16）到约 1/22（NVFP4），但每条序列有一块与长度无关的 60 MiB 状态。这两种内存要用不同的方式管理：KV 按 token 增长，用块分配；状态按序列固定，用定长槽位分配。DeepSeek-V4 的技术报告（[arXiv 2606.19348](https://arxiv.org/abs/2606.19348) 第 3.5 节）里是同样的结构：压缩后的 CSA/HCA KV 用常规的分块 KV 缓存，滑动窗口（SWA）的 KV 和尚未凑满压缩块的尾部 token 当作"状态"，放在按序列预分配的定长状态缓存里。本篇先讲按 token 增长的那部分，最后回到混合模型。

## 朴素做法浪费在哪里

早期系统（PagedAttention 论文对比的 FasterTransformer、Orca）给每个请求预留一段**连续**显存，长度按最大可能长度（比如 2048 token）分配，因为张量要求连续存储。浪费来自三处：

- **预留（reservation）**：请求实际只生成 200 token，却占了 2048 个槽位，直到请求结束；
- **内部碎片**：最终长度短于预留长度的部分永远不会被用到；
- **外部碎片**：不同请求预留的长度不同，释放后留下的空洞不一定能放下下一个请求。

PagedAttention 论文（Kwon et al., SOSP 2023）实测这些系统里只有 **20.4%–38.2%** 的 KV 缓存显存存着真正的 token 状态。另外，同一个提示采样多个输出（parallel sampling、beam search）时，各输出的提示部分 KV 完全相同，但连续存储没法共享。

## PagedAttention：块表

做法直接：

1. 启动时把可用显存一次性切成固定大小的**物理块**（physical block），每块存 `block_size` 个 token 的 K 和 V（vLLM 默认 16）。所有块放进一个空闲队列。
2. 每个请求有一张**块表**（block table）：一个整数数组，第 $i$ 项是"这个请求第 $i$ 个逻辑块存在哪个物理块"。第 $t$ 个 token 在逻辑块 $\lfloor t/16 \rfloor$、块内偏移 $t \bmod 16$。
3. 请求的 token 数每跨过一个块边界，就从空闲队列取一个块追加到块表末尾。请求结束，把块还回队列。
4. 注意力 kernel 接收块表，按表查到每个 K/V 块的物理位置再读，而不是假设 K/V 连续。

于是浪费只剩每个请求最后一个没填满的块（平均半块，8 个 token），且没有外部碎片（所有块一样大）。论文图 2 中 vLLM 的 KV 显存约 96% 存着真实 token；在同样延迟下吞吐是 FasterTransformer、Orca 的 2–4 倍。

注意力本身按块计算，用的就是 [FlashAttention](06-flashattention.md) 的在线 softmax：每读一个 K/V 块更新一次 $(m, \ell, \mathrm{acc})$，块在哪个物理地址不影响结果。

下面的交互图里，请求按时间到达、每步生成一个 token、生成完就归还块。勾选"前缀缓存"时，共享系统提示的请求直接复用同一组物理块（块上显示引用计数 ×2、×3）。

<div class="viz" id="viz-07-block-table"></div>
<script src="/llm-fundamentals/assets/07-block-table.js"></script>

试一试：取消勾选"前缀缓存"，记下某一时刻的"已用块"；再勾选它，预测同时在跑的 $k$ 个共享请求会少占 $2(k-1)$ 块（共享前缀是 2 个整块），再看图上的"已用块"和块上的 ×k 引用计数核对。

### 引用计数与写时复制

一个物理块可以出现在多张块表里，所以每个块带一个引用计数（reference count）。并行采样 $n$ 个输出时，提示的块被 $n$ 张块表共享，引用计数为 $n$。如果提示最后一块没填满，第一个要往里写新 token 的输出发现引用计数 > 1，就分配一个新块、复制内容、把自己块表里的那一项指过去、原块引用计数减 1。这就是块粒度的写时复制（copy-on-write，CoW）。其余输出依次处理，最后一个直接写原块。

模拟器 [07_paged_kv.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/07_paged_kv.py) 的 `cow_demo`（提示 1000 token，$n=4$，每个输出 200 token）实测：

```
blocks with sharing + CoW: 114  (CoW copies: 3)
blocks without sharing   : 300  -> saved 62.0%
```

## 连续批处理：每一步重新组批

静态批处理（static batching）把一批请求一起开始，等最长的那个生成完才接下一批。短请求早早结束后，它的位置空着，新请求在门外排队。

连续批处理（continuous batching，也叫迭代级调度 iteration-level scheduling）在**每一次前向（每生成一个 token）之后**重新决定批次：结束的请求立刻移出、归还块，等待的请求立刻加入。这要求 kernel 能处理"每条序列长度不同"的批次。vLLM V1 的做法是把所有请求这一步的 token 拼成一条长序列（不补零），用位置下标和每条序列的块表保证每个 token 只看到自己序列的 KV。

### vLLM V1 调度器：一个 token 预算

[vLLM 架构文档](https://docs.vllm.ai/en/latest/design/arch_overview/) 的描述：调度器以 token 预算为中心，每步用 `max_num_batched_tokens` 的预算覆盖运行中和等待中的请求，**没有单独的 prefill 阶段和 decode 阶段**。每个请求只记录"已经算好 KV 的 token 数"，调度器给它分配 token 去补上差距。同一个循环处理 chunked prefill、前缀缓存和投机解码。

一步的顺序（按 Inside vLLM 一文对 V1 代码的拆解）：

1. 先排运行队列（running）里的请求：解码中的请求要 1 个 token（投机解码时更多），prefill 没做完的请求要剩余的提示 token；对每个请求调用 KV 管理器的 `allocate_slots`，按 $\lceil$新 token 数 / 16$\rceil$ 补齐块，然后从预算里扣掉；
2. 预算有剩余时，再从等待队列（waiting）取请求：先查前缀缓存有几个块已经算好，再 `allocate_slots`，移入运行队列；
3. 前向（worker → model runner），采样；
4. 后处理：追加 token，检查停止条件；结束的请求归还块。

核心片段（模拟器里的同一逻辑）：

```python
budget, sched = TOKEN_BUDGET, []                     # 每步 token 预算
for r in running:                                    # 1) 运行中的请求优先
    n = min(len(r.prompt) - r.computed, budget) if r.computed < len(r.prompt) else 1
    need = ceil_div(r.computed + n, BLOCK) - len(r.blocks)
    while need > pool.num_free():                    # 块不够：抢占最后加入的请求
        victim = running.pop()
        pool.release(victim.blocks); victim.reset()  # 释放块，进度清零（重算）
        waiting.appendleft(victim)                   # FCFS 下放回等待队列队首
    r.blocks += [pool.alloc() for _ in range(need)]
    sched.append((r, n)); budget -= n
while waiting and budget > 0:                        # 2) 再接纳等待中的请求
    r = waiting[0]
    n = min(len(r.prompt) - r.computed, budget)      # 长提示被切成多步：chunked prefill
    ...
```

### chunked prefill

一个 3 万 token 的提示如果一步做完，这一步会非常长，所有正在解码的请求这一步都拿不到新 token，输出出现明显卡顿。chunked prefill 把长提示切成若干块，每步只处理一块，和解码请求放在同一批次里。Sarathi-Serve（[arXiv 2403.02310](https://arxiv.org/abs/2403.02310)，OSDI 2024）提出这种"不暂停正在进行的解码"的调度（stall-free scheduling），自述在单张 A100 上服务 Mistral-7B 的容量比 vLLM（当时版本）高 2.6 倍。在 vLLM V1 里它不需要单独的模式，就是 token 预算的自然结果：预算不够就只算一部分提示。

### 抢占：重算还是换出

显存里的块不够了（解码中的请求越来越长），必须让某些请求让出块。PagedAttention 论文给了两种恢复方式：

- **换出（swap）**：把被抢占请求的块复制到 CPU 内存，之后再拷回；
- **重算（recompute）**：直接丢掉，重新调度时把"提示 + 已生成的 token"当作一个新提示做一次 prefill。prefill 是计算密集的、并行度高，往往比逐 token 生成时快得多。

vLLM V1 文档写明：被抢占的请求释放全部块，进度清零，回到等待队列（先来先服务（First-Come-First-Served，FCFS）下放在队首，Priority 下按优先级和到达时间插入）；**重新接纳时重算，不从 CPU 换回**；前缀缓存或 KV connector 可以立刻恢复一部分进度。抢占谁由调度策略决定：FCFS 抢占最后加入的运行中请求，Priority 抢占优先级最低的。

### 模拟器实测：四种策略对比

[07_paged_kv.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/07_paged_kv.py) 用同一条合成请求流（600 个请求，泊松到达，提示长度均值 530，输出长度均值 205，60% 的请求共用 4 个系统提示之一），在 65,536 个 token 槽位（4096 块 × 16）的 KV 池上比较四种策略。不跑模型，每步耗时用一个自拟的成本模型（每步固定 8 ms + 每 token 0.02 ms），这两个常数不是任何真实 GPU 的测量值。**下表的 tok/s、秒数只在四种策略之间相对比较才有意义，不能当作真实吞吐或延迟。**Mac 上运行约 8 秒，真实输出：

```
trace: 600 requests over 14.8s, prompt mean 530 (max 1743), output mean 205 (max 1596) tokens
KV pool: 4096 blocks x 16 = 65536 token slots; max-len reservation fits 32 requests

policy          out tok/s mean batch  KV util TTFT p50 s latency p50 s preempt prefix hit
static                890        7.6     8.2%      62.54         63.68       0       0.0%
cont+reserve         2637       26.0    33.6%      11.25         13.44       0       0.0%
cont+paged           4447       54.7    98.4%       1.38          3.87      91       0.0%
cont+paged+apc       5074       51.0    97.8%       0.02          1.64       0      61.0%
```

表头：out tok/s 是输出吞吐，mean batch 是平均每步请求数，KV util 是 KV 槽位中存真实 token 的比例，preempt 是抢占次数，prefix hit 是提示 token 的前缀缓存命中率；apc 指自动前缀缓存（Automatic Prefix Caching）。逐行解释：

- **static**：每个请求预留 2048 槽位，最多 32 个并发；一批开始后要等最慢的结束。已结束请求的槽位仍被占着，KV 利用率只有 8.2%，排队让首 token 时间（Time To First Token，TTFT）中位数到 62 秒。
- **cont+reserve**：每步都能补进新请求，吞吐提高到 3 倍，但仍按最大长度预留，并发上限还是 32，利用率 33.6%——和 PagedAttention 论文测到的 20.4%–38.2% 在同一区间。
- **cont+paged**：按需分配块，平均每步批次 54.7，利用率 98.4%，吞吐再提高 1.7 倍。代价是 91 次抢占：按需分配时调度器不知道请求最终多长，块用完时只能抢占后重算。
- **cont+paged+apc**：加上前缀缓存，61% 的提示 token 直接命中缓存不用算，TTFT 中位数降到 0.02 秒；省下的 prefill 算力和块让抢占降到 0。

## 前缀缓存

很多请求的开头完全相同：系统提示、少样本示例、多轮对话的历史、同一份文档上的多个问题。它们的 KV 也完全相同（KV 只依赖于这个位置及之前的 token），算过一次就可以复用。

### vLLM：块哈希 + LRU 空闲队列

[vLLM 前缀缓存设计文档](https://docs.vllm.ai/en/stable/design/prefix_caching/) 的做法：

- 每个**满的**块算一个哈希：`hash(父块哈希, 本块 token 元组, 额外信息)`。父块哈希把整个前缀串起来，所以同样 16 个 token 出现在不同前缀后面会得到不同哈希。额外信息包括 LoRA ID、多模态输入（图片）的哈希、`cache_salt`。只缓存满块。v0.11 起默认哈希是 `sha256`（可选 `sha256_cbor`、`xxhash` 等）。
- 一个哈希表 `block_hash → 物理块`。新请求到来时，逐块算哈希、从头查，直到第一个未命中，命中的块引用计数 +1、直接写进块表。
- 引用计数降到 0 的块**不清空**，而是放回空闲队列尾部，内容和哈希都保留，之后还能命中。分配新块时从队首取，如果取到的块还挂着哈希，就在这时把它从哈希表删掉——这就是 LRU 驱逐。请求结束时块按**逆序**放回，因为一个请求最后的块包含最长的前缀，最不可能被别人复用，应该最先被驱逐。
- 多租户隔离：请求带 `cache_salt` 时它被混进第一个块的哈希，只有相同 salt 的请求能互相命中，防止通过延迟差异推测别人的提示内容。

模拟器里的 `BlockPool` 和 `block_hashes` 就是这套逻辑的缩小版：

```python
def block_hashes(tokens):                 # 每个满块：hash(父哈希, 本块 token)
    hs, parent = [], b""
    for i in range(0, len(tokens) - len(tokens) % BLOCK, BLOCK):
        parent = hashlib.sha256(parent + str(tokens[i:i + BLOCK]).encode()).digest()
        hs.append(parent)
    return hs

def release(self, blocks):
    for b in reversed(blocks):            # 尾部的块先进入 LRU 队列 → 先被驱逐
        self.ref[b] -= 1
        if self.ref[b] == 0:
            self.free[b] = None           # 保留内容和哈希，放到队尾
```

### SGLang：基数树 RadixAttention

SGLang（[arXiv 2312.07104](https://arxiv.org/abs/2312.07104)，NeurIPS 2024）把所有请求的 token 序列存成一棵基数树（radix tree）：每条边是一段 token，节点挂着对应的 KV。新请求在树上做最长前缀匹配；插入时按需分裂边；驱逐时用 LRU 删叶子节点。每个节点有引用计数，正被运行中请求使用的节点不能驱逐。它不预留固定大小的缓存区，缓存和运行中请求共享同一个内存池，等待的请求多时会把缓存全部挤掉以换取更大批次。

SGLang 论文还提出缓存感知调度：等待队列按匹配到的前缀长度排序（longest-shared-prefix-first），并证明离线情况下按基数树深度优先顺序调度能达到最优命中率。论文也指出这种贪心策略可能让某些请求饿死。

两种实现的差别：vLLM 以块为粒度（不满一块的尾部不缓存），用哈希表 O(1) 查每个块；SGLang 以 token 为粒度匹配，树结构天然支持按前缀调度。

### 真实负载里能复用多少

阿里云的 [KVCache Cache in the Wild](https://arxiv.org/abs/2506.02634)（USENIX ATC 2025）分析了两条一天的生产追踪：Trace A 是面向消费者的服务（聊天、文件理解、多模态、搜索），Trace B 是企业客户的 API 调用。在缓存容量无限大的理想情况下，KV 块命中率分别为 **62%** 和 **54%**，而以往用合成负载的研究常假设 80% 以上。其他发现：

- 复用在请求之间高度偏斜；**单轮请求之间的复用和多轮对话的复用同样重要**（比如 API 调用共用相同的系统提示）；
- 对所有请求混在一起看，复用间隔和概率差异很大，但按请求类别分开看，规律相当可预测；
- 达到理想命中率所需的缓存容量并不大。

论文据此提出按负载特征调整的驱逐策略，在缓存容量有限时比 LRU 更好。LMCache 论文（[arXiv 2510.09665](https://arxiv.org/abs/2510.09665)）的企业部署经验从另一面印证：业界常用的上下文截断（超长时删掉中间的历史）会让前缀命中率降到一半，因为截断后前缀变了。

## 单机放不下：分离与分层

### prefill/decode 分离

prefill 是计算密集的，decode 是带宽密集的（见 [GPU 性能模型](05-gpu-performance-model.md)）。放在同一张卡上时，一个长 prefill 会拖慢同批所有解码请求的每 token 时间（Time Per Output Token，TPOT），chunked prefill 只能缓解。DistServe（[arXiv 2401.09670](https://arxiv.org/abs/2401.09670)，OSDI 2024）把两阶段放到不同 GPU 上：prefill 实例算完把 KV 传给 decode 实例，两边各自选并行方式和资源数，分别满足 TTFT 和 TPOT 的服务等级目标（Service Level Objective，SLO）；自述在满足延迟约束的前提下，能多服务 7.4 倍请求或把 SLO 收紧 12.6 倍。

Mooncake（[arXiv 2407.00079](https://arxiv.org/abs/2407.00079)）是 Moonshot AI 服务 Kimi 的平台，以 KV 缓存为中心设计：prefill 池和 decode 池分开；利用 GPU 集群里闲置的 CPU、DRAM、SSD 组成分布式 KV 缓存池，节点间用 RDMA 传 KV；全局调度器按"哪里已经有这个前缀的 KV"来分配 prefill 实例；过载时根据预测提前拒绝请求。长提示的 prefill 用分块流水线并行（chunked pipeline parallelism）跨节点做，并逐层边算边传 KV。论文自述在真实负载下让 Kimi 多处理 75% 的请求。

在 vLLM 里，分离通过 KV connector 实现（Inside vLLM 一文第二部分）：调度器在查完本地前缀缓存后调用 connector 的 `get_num_new_matched_tokens` 查外部 KV；prefill 实例在前向结束时把 KV 写出（`wait_for_save`），decode 实例在前向开始时读入（`start_load_kv`），也可以逐层传输。

### KV 分层：GPU → CPU → SSD

前缀缓存的容量上限是 GPU 显存。把驱逐出 GPU 的 KV 放到 CPU 内存、本地 SSD 或远端存储，命中时读回来，比重算便宜（只要读回带宽够）。LMCache 是 vLLM 和 SGLang 都能接的开源 KV 缓存层，支持跨请求的卸载复用和 PD 分离中的跨实例传输，提供 pin、lookup、移动、压缩等控制接口，自述与 vLLM 组合在多轮问答、文档分析等负载上吞吐最高提升 15 倍。DeepSeek-V4 在服务时用磁盘 KV 存储消除共享前缀的重复 prefill：压缩后的 CSA/HCA KV 全部落盘；体积约为压缩 KV 8 倍的 SWA KV 提供三种策略——全量存、每隔 $p$ 个 token 存一次窗口检查点（命中后从最近检查点重算尾部）、完全不存（命中后多重算一些），在存储量和重算量之间取舍。

## 推理引擎内部：一个请求在 vLLM V1 里怎么走

前面讲的块表、token 预算、前缀缓存都是引擎核心进程里的数据结构。这一节把它们串到真实代码上。文件路径以 2026-12-26 的 vLLM `main` 分支为准（[github.com/vllm-project/vllm](https://github.com/vllm-project/vllm)），版本之间会移动，读代码时用类名搜索。

### 调用路径

<figure>
<svg viewBox="0 0 680 290" width="100%" xmlns="http://www.w3.org/2000/svg" font-size="11">
<defs><marker id="a07" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10z"/></marker></defs>
<rect x="10" y="20" width="150" height="80" rx="6" fill="#e3f2fd" stroke="#555"/>
<text x="85" y="40" text-anchor="middle" font-weight="bold">API 服务进程</text>
<text x="85" y="58" text-anchor="middle">HTTP（OpenAI 兼容）</text>
<text x="85" y="74" text-anchor="middle">AsyncLLM：分词、模板</text>
<text x="85" y="90" text-anchor="middle">反分词、流式返回</text>
<rect x="250" y="20" width="180" height="120" rx="6" fill="#fff3e0" stroke="#555"/>
<text x="340" y="40" text-anchor="middle" font-weight="bold">EngineCore 进程（忙循环）</text>
<text x="340" y="60" text-anchor="middle">Scheduler.schedule()</text>
<text x="340" y="76" text-anchor="middle">KVCacheManager / BlockPool</text>
<text x="340" y="92" text-anchor="middle">execute_model → sample_tokens</text>
<text x="340" y="108" text-anchor="middle">update_from_output()</text>
<text x="340" y="126" text-anchor="middle">waiting / running 队列</text>
<rect x="520" y="20" width="150" height="50" rx="6" fill="#e8f5e9" stroke="#555"/>
<text x="595" y="40" text-anchor="middle" font-weight="bold">GPU worker 0</text>
<text x="595" y="58" text-anchor="middle">GPUModelRunner</text>
<rect x="520" y="80" width="150" height="50" rx="6" fill="#e8f5e9" stroke="#555"/>
<text x="595" y="100" text-anchor="middle" font-weight="bold">GPU worker 1..TP−1</text>
<text x="595" y="118" text-anchor="middle">同一批输入，各算一片</text>
<path d="M160 50 L250 50" stroke="#333" marker-end="url(#a07)"/><text x="205" y="44" text-anchor="middle">ZMQ 请求</text>
<path d="M250 90 L160 90" stroke="#333" marker-end="url(#a07)"/><text x="205" y="104" text-anchor="middle">ZMQ 输出</text>
<path d="M430 50 L520 45" stroke="#333" marker-end="url(#a07)"/>
<path d="M430 80 L520 105" stroke="#333" marker-end="url(#a07)"/><text x="475" y="35" text-anchor="middle">SchedulerOutput</text>
<text x="20" y="168">一步 step()：① schedule 选请求、分配块</text>
<text x="20" y="186">→ ② worker 准备输入（token、位置、块表、slot mapping）→ ③ 前向（CUDA graph 重放或 eager）</text>
<text x="20" y="204">→ ④ 采样（结构化输出时先套 grammar bitmask）</text>
<text x="20" y="222">→ ⑤ update_from_output 追加 token、判断停止、释放块 → 输出经 ZMQ 回到 API 进程。</text>
<text x="20" y="250">TP=4 时：1 个 API 进程 + 1 个 EngineCore + 4 个 worker。</text>
<text x="20" y="268">异步调度时，CPU 在 GPU 跑第 n 步的同时调度第 n+1 步。</text>
</svg>
<figcaption>图：vLLM V1 的进程与一步的调用顺序。调度只在 EngineCore 里做一次，所有 TP worker 拿到同一份调度结果。</figcaption>
</figure>

按源文件走一遍（括号里是关键类或函数）：

| 步骤 | 文件 | 做什么 |
|---|---|---|
| 1 | `vllm/entrypoints/openai/api_server.py` | HTTP 入口，`/v1/chat/completions` 等路由 |
| 2 | `vllm/v1/engine/async_llm.py`（`AsyncLLM`） | 套聊天模板、分词，生成 `EngineCoreRequest`；收到输出后反分词、检查停止串、流式返回 |
| 3 | `vllm/v1/engine/core_client.py` | 通过 ZMQ 把请求发给引擎核心进程 |
| 4 | `vllm/v1/engine/core.py`（`EngineCoreProc.run_busy_loop`、`EngineCore.step`） | 忙循环：收新请求 → `step()` → 发输出 |
| 5 | `vllm/v1/core/sched/scheduler.py`（`Scheduler.schedule`、`update_from_output`） | token 预算调度、抢占、产出 `SchedulerOutput` |
| 6 | `vllm/v1/core/kv_cache_manager.py`（`get_computed_blocks`、`allocate_slots`、`free`）+ `block_pool.py` | 前缀缓存查找、块分配、LRU 空闲队列 |
| 7 | `vllm/v1/executor/multiproc_executor.py` → `vllm/v1/worker/gpu_worker.py` | 把 `SchedulerOutput` 广播给每张卡的 worker |
| 8 | `vllm/v1/worker/gpu/model_runner.py`（`GPUModelRunner.execute_model`） | 更新持久批（`input_batch.py`）、块表（`block_table.py`），选 CUDA graph（`cudagraph_utils.py`），前向，采样 |

`EngineCore.step()` 的主体只有几行（摘自 `vllm/v1/engine/core.py`，省略了统计代码）：

```python
scheduler_output = self.scheduler.schedule(...)                    # ① 选请求、分配块
future = self.model_executor.execute_model(scheduler_output, non_block=True)  # ②③ 前向
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)   # 结构化输出的掩码
model_output = self._wait_for_output(future)
if model_output is None:
    model_output = self.model_executor.sample_tokens(grammar_output)   # ④ 采样
engine_core_outputs = self.scheduler.update_from_output(               # ⑤ 追加 token、释放块
    scheduler_output, model_output)
```

### 调度器的一步：两个队列、两个上限

`Scheduler` 持有 `waiting` 和 `running` 两个队列，每步受两个上限约束：

- `max_num_batched_tokens`：这一步最多处理多少个 token（prefill 的提示 token + 每个解码请求的 1 个 token）；
- `max_num_seqs`：这一步最多有多少条序列。

顺序是先 `running` 后 `waiting`：已经在跑的解码请求每个要 1 个 token，先扣预算；剩下的预算给 prefill。vLLM 的[优化文档](https://docs.vllm.ai/en/latest/configuration/optimization/)写明：V1 默认开启 chunked prefill，调度"先把所有待解码请求排进批，再排 prefill；放不下的 prefill 自动切块"。预算越小，解码请求的 token 间延迟（ITL）越稳；预算越大，TTFT 越短。文档给的经验：`2048` 偏 ITL，追求吞吐时 `> 8192`。

块不够时抢占。源码里的选择逻辑（`scheduler.py`）：

```python
if self.policy == SchedulingPolicy.PRIORITY:
    preempted_req = max(self.running, key=lambda r: (r.priority, r.arrival_time))
else:                                   # FCFS：抢最后加入的
    preempted_req = self.running[-1]
```

被抢占的请求释放全部块，回到 `waiting`；重新被调度时按"提示 + 已生成 token"重做 prefill。文档写明 V1 的默认抢占模式是重算（`RECOMPUTE`）而不是换出（`SWAP`），因为在 V1 架构里重算开销更低；前缀缓存还在的话，重算时大部分块直接命中。日志里出现 `preempted by PreemptionMode.RECOMPUTE` 就说明 KV 池不够。

### model runner：输入准备、CUDA graph、注意力后端

`GPUModelRunner` 在每张卡上做三件事：

1. **输入准备**。它维护一个跨步持久的批（`input_batch.py`）：只对新增、结束、被抢占的请求做增量修改，不每步重建。每步拼出 4 组张量：`input_ids`（这一步所有请求的 token 首尾相接，[num_tokens]）、`positions`（每个 token 在自己序列里的位置）、块表（[num_reqs, max_blocks]）、`slot_mapping`（每个新 token 的 K/V 写到 KV 池的哪个槽位，= 物理块号 × block_size + 块内偏移）。注意力 kernel 只认这几个张量。
2. **CUDA graph**。解码步的单步计算量很小，CPU 逐个发射几百个 kernel 的时间会成为瓶颈。CUDA graph 把一次前向的 kernel 序列录下来，之后一次提交整段重放。但图里的张量形状是固定的，所以只能按若干个批大小**分桶**预先捕获，批大小落在两个桶之间时补空位到上面那个桶。上表第 8 步的 `vllm/v1/worker/gpu/model_runner.py` 是 **model runner V2**：当前 `main` 上 `gpu_worker.py` 只从这里导入 `GPUModelRunner`，旧的 `vllm/v1/worker/gpu_model_runner.py` 已不存在。V2 把 prefill 图和解码图分开捕获（`vllm/config/compilation.py`）：
   - 解码图按**请求数**分桶，上限是 `max_decode_cudagraph_capture_requests`。默认网格（`decode_cudagraph_capture_grid`）是 1 到 6 逐个捕获，之后步长取"不超过 $0.65\,n^{2/3}$ 的最大 2 的幂"：8 起步长 2，16 起 4，48 起 8，128 起 16，352 起 32。默认上限在 H100 这类非 SM100 卡上是 512（平台默认的最大捕获尺寸能装下的请求数），共 48 个尺寸；在 SM100（B200 等）上等于 `max_num_seqs`，1024 时 64 个。37 条请求的解码批补 3 个空位，重放 40 的图。
   - prefill 图（以及混合了 prefill 的批）按 **token 数**分桶，上限 `max_prefill_cudagraph_capture_tokens`（SM100 上默认 8192，其他卡用平台默认的最大捕获尺寸）。
   - 旧 runner 的 `cudagraph_capture_sizes` / `max_cudagraph_capture_size` 和它那套 `[1, 2, 4] + range(8, 256, 8) + range(256, max+1, 16)` 的 51 个尺寸，源码文档已标为 "Deprecated with model runner V2"。

   每个图都要占显存，捕获发生在 KV 池分配之前（见下一节的显存账本）。`--enforce-eager` 关掉 CUDA graph，启动快、解码慢，用于调试。
3. **注意力后端选择**。每个注意力层通过 `get_attn_backend()` 选一个实现，实现都在 `vllm/v1/attention/backends/`：`flash_attn.py`、`flashinfer.py`、`triton_attn.py`、`mla/`（DeepSeek 系列的 MLA）、`gdn_attn.py`（Gated DeltaNet）、`mamba_attn.py` 等。后端决定 KV 的内存布局、支持哪些 KV 精度和块大小，也决定能不能把整步捕获进 CUDA graph。可以用 `--attention-backend` 强制指定。混合模型（如 Qwen4）同一个模型里会有多个后端并存。

### PD 分离时 KV 怎么传

vLLM 的 [Disaggregated Prefilling 文档](https://docs.vllm.ai/en/latest/features/disagg_prefill/) 把生产用的连接器列为 `NixlConnector` 和 `MooncakeConnector`（源码在 `vllm/distributed/kv_transfer/kv_connector/v1/nixl/` 和 `.../mooncake/`）。`NixlConnector` 仍是配置里写的注册名；`kv_connector/factory.py` 在创建时读 `kv_connector_extra_config` 里的 `transfer_mode`（默认 `pull`，可选 `push`），解析成 `NixlPullConnector` 或 `NixlPushConnector`。下面按默认的 pull 模式讲。流程：

1. 代理（proxy/路由器）把请求先发给 prefill 实例；
2. prefill 实例做完 prefill 后暂不释放这些块，在响应里带回 `kv_transfer_params`（KV 在哪个实例、哪些块号）；
3. 代理把请求连同这些参数转给 decode 实例；decode 实例的调度器通过 connector 的 `get_num_new_matched_tokens` 得知这些 token 的 KV 可以远程取，分配本地块，worker 用 RDMA 读，把 KV 从 prefill 实例的显存**拉**到自己的显存（[NIXL connector 文档](https://docs.vllm.ai/en/latest/features/nixl_connector_usage/)里的时序图就是 "D pulls KV from P"）；
4. 传完后 prefill 实例释放块。多轮对话时还可以反过来，让 prefill 实例从 decode 实例拉回上一轮的 KV，只算新 token。

NIXL（NVIDIA Inference Xfer Library，[github.com/ai-dynamo/nixl](https://github.com/ai-dynamo/nixl)）是一个点对点传输库，对 GPU 显存、CPU 内存、文件和对象存储提供统一接口，底层通过插件走 UCX、GDS 等。Mooncake 的传输引擎来自 Kimi 的 Mooncake 系统。文档特别提醒：**PD 分离不提高吞吐**，它解决的是尾部 ITL：避免长 prefill 插进解码批。连接器配置示例：

```bash
vllm serve <model> --kv-transfer-config \
  '{"kv_connector":"NixlConnector","kv_role":"kv_both"}'
```

传输量可以用本篇的公式估：Llama-3.1-8B 一个 8K token 的提示要传 8192 × 128 KiB = 1 GiB；Qwen4-35B-A3B（BF16 KV）只要 8192 × 20,480 B = 160 MiB（含索引器键 20,800 B 时约 162.5 MiB）外加 60 MiB 的 GDN 状态。混合模型的连接器必须同时传 KV 块和状态（vLLM 的 kv_connector 目录里有专门的 `ssm_conv_transfer_utils.py`）。

### MoE 推理：DP 注意力 + EP

DeepSeek-V3/V4、Qwen 的 MoE 模型推理时常用"注意力按数据并行（DP）、专家按专家并行（EP）"。vLLM [Data Parallel 文档](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/) 的描述：

- 每个 DP rank 有自己的 EngineCore、调度器和 KV 缓存，处理不同的请求；注意力层（尤其是 MLA，KV 头只有 1 个，没法按头做 TP）各算各的；
- MoE 层跨所有 rank 组成一个 EP 组（大小 = DP × TP），token 经 all-to-all 发到专家所在的卡（[第 08 篇 EP 一节](08-distributed-training.md#8-ep)、[第 09 篇](09-mixture-of-experts.md)）；
- 因此各 DP rank 的前向必须对齐：某个 rank 没有请求时也要跑一次空的"dummy"前向参加 all-to-all，由单独的 DP Coordinator 进程协调。

all-to-all 的实现由 `--all2all-backend` 选：[Expert Parallel 部署文档](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/)列出 `deepep_high_throughput`（适合 prefill）、`deepep_low_latency`（适合解码，支持 CUDA graph）、`mooncake_ep`、FlashInfer 的 NVLink 实现等。专家负载不均时用 `--enable-eplb` 在运行中重新分配专家副本。启动示例：`vllm serve <model> --data-parallel-size 8 --enable-expert-parallel`。

## 推理显存账本与 OOM 排查

下面会用到 NVFP4（4 位浮点格式，见[第 16 篇](16-quantization.md)）和 GDN 递归状态（见[第 13 篇](13-linear-attention-hybrid.md)）；这里只把它们当作给定的字节数。

一张卡的显存在推理时分成五块：

| 项 | 由什么决定 | 何时分配 |
|---|---|---|
| 权重 | 参数量 × 精度；TP/EP 切分后每卡一份 | 启动时加载 |
| 激活与临时缓冲 | 每步最大 token 数（`max_num_batched_tokens`）× 隐藏维、MoE 中间张量、采样用的 logits（[num_seqs, V]） | 每步复用，启动时用一次最大规模的假前向测出峰值 |
| CUDA graph | 捕获的图个数和最大批大小 | 启动时捕获 |
| KV 缓存 / 状态池 | 上面三项用剩的部分 | 最后一次性分配，切成块 |
| 碎片与余量 | PyTorch 缓存分配器里空闲但还被占着的段 | 运行中 |

KV 池是"剩下多少就分多少"，所以前三项每多占 1 GiB，KV 池就少 1 GiB，可并发序列数随之下降。

**`gpu_memory_utilization` 的含义变了**。vLLM 当前文档（[GPU Memory Utilization](https://docs.vllm.ai/en/latest/configuration/optimization/#gpu-memory-utilization)）：在 CUDA 和 ROCm 上，vLLM 在 CUDA graph 捕获和预热之后**实测**剩余显存来决定 KV 池大小（extensible KV cache），保留测到的临时内存加一份安全余量，所以 `gpu_memory_utilization` 默认是 1.0，一般不用调；显式设一个小于 1.0 的值，就是给整个实例设硬上限，少的部分全部从 KV 池扣。只有同卡还有别的进程、统一内存设备、RL 训练里要在线更新权重、某些 KV connector 自己另分配缓冲时才需要调低。在其他平台，或者使用 `--kv-cache-memory`、`--num-gpu-blocks-override` 等回退到估算的方式时，它仍是"vLLM 可用显存的比例"，默认 0.92。旧教程里"调到 0.9"的建议不一定适用于当前版本。

**`max_num_seqs` 与 `max_num_batched_tokens`**。源码 `vllm/engine/arg_utils.py`：在显存 ≥ 70 GiB 的非 A100 卡（H100、H200）上，`vllm serve` 的默认值是 `max_num_batched_tokens = 8192`、`max_num_seqs = 1024`；显存 ≥ 160 GiB（B200 等）时 `16384` / `1024`；其他卡 `2048` / `256`。它们和显存的关系：

- `max_num_batched_tokens` 决定激活峰值；调大会让 KV 池变小（启动时测出的临时内存变大），也会让 prefill 图更宽；
- `max_num_seqs` 决定 model runner 里按请求数分配的缓冲和解码 CUDA graph 的最大尺寸；它本身不占 KV，但如果 KV 池装不下这么多序列，实际并发由 KV 池决定，多出来的请求排队或被抢占；
- 两者都是**每个 DP rank** 的上限。

### 算例：Qwen4-35B-A3B 放在一张 H100 SXM 80GB 上

[07_serving_memory.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/07_serving_memory.py) 用 config.json 和部署论文的实测数据做这笔账（纯算术，无需 GPU）。论文用的是 H100 NVL（规格 94 GB、3.9 TB/s，`nvidia-smi` 可见 95,830 MiB），本文换算到 H100 SXM（规格 80 GB、3.35 TB/s，`nvidia-smi` 显示 81,559 MiB）。真实输出：

```
[反推] H100 NVL: 可见 93.58 GiB - 其他进程 0.93 - 权重 36.97 - KV/状态池 49.90 = 其余 5.78 GiB (激活/临时缓冲 + CUDA graph + 通信缓冲 + 安全余量，论文未拆分)
[反推] vLLM 自报容量：无 MTP 9.3 KiB/token，MTP-3 17.4 KiB/token（解析值 NVFP4 只有 5.9 KiB：状态页对齐和草稿模型缓存也算在池里）

[H100 80GB 账本] 总 79.65 GiB = 权重 36.97 + 其余开销 5.78(沿用 NVL 反推值) + KV/状态池 36.89 GiB
    上下文 T  KV 精度    每序列 MiB     最多序列
     2048   BF16      100.6      375
     2048  NVFP4       71.9      525
     8192   BF16      222.5      169
     8192  NVFP4      107.5      351
    32768   BF16      710.0       53
    32768  NVFP4      250.0      151
   131072   BF16     2660.0       14
   131072  NVFP4      820.0       46
```

读法：

- 权重 39.7 GB 是论文表 1 的 FP8 权重（20.5 GB 的 n-gram 嵌入表放在主机内存，不占显存）。
- "其余 5.78 GiB"是从论文数据反推的：可见显存减去其他进程、权重和 vLLM 报告的 49.9 GiB 池。论文没有把它拆成激活、CUDA graph、余量各多少，本文也不编；换到 80GB 卡上沿用这个值是假设，实际以启动日志为准。
- 每条序列 = 60 MiB 状态 + $T$ × 每 token KV（表里的 KV 按论文表 1 的口径含索引器键：BF16 20,800 B、NVFP4 6,080 B）。短上下文（2K）时状态占大头（BF16 KV 下 60 / 100.6 = 60%），所以短请求的并发上限主要由状态决定；128K 时 KV 占 93%（NVFP4，760 / 820）到 98%（BF16，2600 / 2660）。这就是论文说的"短请求受状态内存限制，长请求受 KV 内存限制"。
- 解析值是下界。论文在 NVL 上用 vLLM 自报的 token 容量反推，每 token 实际成本是解析值的 1.6 倍（无 MTP）到 2.9 倍（MTP-3），因为 vLLM 把注意力块和 GDN 状态页对齐成同样大小（日志里注意力块被调到 2,176 token），MTP 草稿模型的缓存也从同一个池里分。所以 H100 SXM 上实际并发要按表里的数除以 1.6–2.9 估。
- 默认 `max_num_seqs = 1024` 在这里不是瓶颈；论文里 SGLang 开 MTP 时把并发限制在 48，那才是瓶颈。

### OOM 和抢占怎么排查

| 现象 | 先看 | 常见原因与处理 |
|---|---|---|
| 启动时 OOM（加载权重阶段） | 权重大小 vs 单卡显存 | 权重放不下：加 TP/PP/EP，或换 FP8/更低精度权重（[第 16 篇](16-quantization.md)） |
| 启动时 OOM（profile / 捕获 CUDA graph 阶段） | 日志里 profile 和 graph capture 的显存 | `max_num_batched_tokens` 太大、捕获尺寸太多；调小它们，或先用 `--enforce-eager` 确认是 graph 的问题 |
| 启动报"KV 缓存装不下一条 max_model_len 的序列" | 日志里的 KV 块数和"最大并发"估计 | 调小 `--max-model-len`，降 KV 精度（`--kv-cache-dtype fp8`），或加卡 |
| 运行中 OOM | 同卡其他进程、connector 缓冲、RL 权重更新缓冲 | 这些是 vLLM 测不到的分配；把 `gpu_memory_utilization` 设到 1.0 以下给它们留空间 |
| 不 OOM 但吞吐低、日志频繁 `preempted` | `/metrics` 的抢占计数和 KV 使用率 | KV 池太小：降 KV 精度、调小 `max_num_seqs`、加 TP 让每卡权重变少 |
| 碎片 | `torch.cuda.memory_reserved()` 远大于 `memory_allocated()` | vLLM 在 KV 池分配后会限制 PyTorch 缓存分配器能保留的量；ROCm 上默认用 expandable segments 减少碎片 |

更系统的显存剖析和 profiler 用法见 [第 17 篇](17-profiling-debugging-eval.md)。

## 上线还需要什么

- **OpenAI 兼容接口**：`vllm serve <model>` 直接提供 `/v1/chat/completions`、`/v1/completions`、`/v1/models` 等，客户端用 OpenAI SDK 改 `base_url` 即可。SGLang 也提供同样的接口。
- **结构化输出（structured output，旧称 guided decoding）**：要求输出满足 JSON Schema、正则或语法。做法是每步把不合法的 token 的 logits 置为 −∞：语法引擎（vLLM 支持 [xgrammar](https://github.com/mlc-ai/xgrammar) 和 [llguidance](https://github.com/guidance-ai/llguidance)）根据当前已生成的前缀算出一个 [V] 位的掩码，就是上面 `step()` 里的 `get_grammar_bitmask`。请求里用 OpenAI 的 `response_format={"type": "json_schema", ...}`，或 vLLM 的 `structured_outputs` 字段；旧的 `guided_json` 等字段在 v0.12.0 已移除（[文档](https://docs.vllm.ai/en/latest/features/structured_outputs/)）。代价是每步多一次 CPU 侧的掩码计算，复杂语法下要看它能否和 GPU 前向重叠。
- **多 LoRA**：一个基座模型加载多个 LoRA 适配器（每个是一对低秩矩阵 $A:[D, r]$、$B:[r, D]$），同一批里不同请求用不同适配器，kernel 按请求取对应的 $A, B$。启动参数 `--enable-lora --lora-modules name=path`，`--max-loras`（一批里最多几个不同适配器）、`--max-lora-rank`；请求的 `model` 字段写适配器名。设置 `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` 后可以通过 `/v1/load_lora_adapter` 在线加载（[文档](https://docs.vllm.ai/en/latest/features/lora/)）。前缀缓存的块哈希包含 LoRA ID，不同适配器之间不会互相命中。
- **KV 感知路由**：多实例时，把请求发到已经缓存了它前缀的实例，可以省掉重复 prefill；但只看缓存会把热门前缀全压到一台机器上。NVIDIA Dynamo 的 [KV 路由器](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/router/router-design)给每个实例算一个代价：要新算的 prefill 块数（扣掉已缓存的前缀块）+ 正在解码的块数，选代价最小的；缓存状态来自各实例上报的 KV 事件（块存入、块驱逐）。llm-d 的 [precise prefix-cache aware routing](https://llm-d.ai/docs/architecture/kv-management/kv-indexer) 也一样：vLLM 用 `--kv-events-config` 通过 ZMQ 发布 `BlockStored`/`BlockRemoved` 事件，路由器据此维护"哪个块在哪个实例"的索引。块哈希的算法必须两边一致（见上文 vLLM 的块哈希）。

<div class="callout prod"><strong>生产中怎么做：</strong>
<ul>
<li><strong>vLLM V1 的进程结构</strong>：见上文"推理引擎内部"。前缀缓存默认开启（vLLM 源码 <code>CacheConfig.enable_prefix_caching</code> 默认 <code>True</code>，可用 <code>--no-enable-prefix-caching</code> 关闭；少数不支持的模型或配置下引擎会自动关掉）。</li>
<li><strong>SGLang 的进程结构</strong>（源码 <code>sglang/srt/entrypoints/engine.py</code> 中 <code>Engine</code> 类的注释）：HTTP 服务、Engine 和 TokenizerManager 在主进程；TokenizerManager 分词并把请求发给 Scheduler 子进程；Scheduler 负责组批、KV 分配（RadixAttention）和 GPU 执行；DetokenizerManager 把输出 token 转回文本流式返回。进程间用 ZMQ。</li>
<li><strong>混合架构的 KV 管理</strong>：Qwen4-35B-A3B 部署分析显示，在单张 H100 NVL 上并发上限由"每序列的递归状态 + 每 token 的 KV"以及各引擎自己的准入限制共同决定；NVFP4 KV 池能放的 token 是 BF16 的 2.1 倍，解码吞吐只差几个百分点（所以 KV 精度主要是容量选择）；混合模型的前缀缓存需要保存状态检查点，投机解码要能回滚递归状态；在共享前缀负载、64 并发时前缀缓存把吞吐提高到 2.5 倍；vLLM 在 64 并发对话负载上达到 4,050 output tokens/s。DeepSeek-V4 同样把 SWA 和未压缩尾部当作定长状态单独分配。</li>
<li><strong>调参的几个旋钮</strong>：<code>max_num_batched_tokens</code>（每步 token 预算，越大吞吐越高但单步越长）、<code>max_num_seqs</code>（并发上限）、<code>gpu_memory_utilization</code>（当前版本在 CUDA 上默认 1.0、按实测剩余显存分 KV；设小于 1.0 是给整个实例设上限，见上文显存账本）、<code>--scheduling-policy</code>（fcfs / priority）、<code>--prefix-caching-hash-algo</code>、KV 精度。抢占频繁时先看 KV 池是否太小。</li>
</ul></div>

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>在一张 GPU 上安装 vLLM，按 <a href="https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/">Automatic Prefix Caching</a> 文档启动一个小模型（例如 Qwen3 系列的小尺寸模型；单张 H100 NVL 上的 Qwen4-35B-A3B 配方见 <a href="https://github.com/divakar-yadav/qwen4-h100-serving">qwen4-h100-serving</a>）。观察：(1) 启动日志里的 KV 缓存块数与"最大并发"估计，与本篇公式算出的每 token 字节数对照；(2) 用 <code>vllm bench serve</code> 在共享前缀负载下开关前缀缓存，对比吞吐和 TTFT，以及 <code>/metrics</code> 里的前缀缓存命中率；(3) 把 <code>gpu_memory_utilization</code> 调低，观察抢占计数上升和吞吐下降；(4) 改变 <code>max_num_batched_tokens</code>，观察 TTFT 与 token 间延迟（Inter-Token Latency，ITL）的取舍；(5) 用 <code>torch.cuda.mem_get_info</code> 和启动日志填出本篇"显存账本"五项在真卡上的实际值，替换 07_serving_memory.py 里借用的 5.78 GiB；(6) 加 <code>--enforce-eager</code> 对比启动时间、KV 块数和单请求解码速度，量出 CUDA graph 的显存代价与收益。</div>

## 读论文时怎么定位

推理服务论文大致改在下面某一层，先判断它在哪层，再找它的对照基线：

- **KV 内存管理**（分页、混合模型的多种 KV、KV 量化/压缩、分层卸载）：看利用率和能放下的并发数，看是否兼容前缀缓存、投机解码、CUDA graph。对照基线应是 vLLM V1 / SGLang 的当前版本，而不是两三年前的版本。
- **单机调度**（token 预算、chunked prefill、优先级、抢占、缓存感知调度）：看在 TTFT 和 TPOT 的 SLO 约束下的有效吞吐（goodput），而不是只看峰值吞吐；看负载是不是合成的。阿里云的追踪表明，合成负载常把前缀命中率高估到 80% 以上，真实是 54%–62%。
- **集群层**（PD 分离、KV 池、路由、自动扩缩容）：看 KV 传输的带宽假设（RDMA、NVLink 还是普通以太网），看长短请求混合时的表现，看过载时的行为（Mooncake 专门讨论了拒绝策略）。
- **工作负载刻画**（追踪分析）：这类论文给其他论文提供"真实输入"，看追踪的来源、时长、有没有多轮和请求类型信息。

离生产的距离：能作为 vLLM/SGLang 的插件或 connector 落地（如 LMCache）的，离生产最近；要求改注意力 kernel 或模型结构的，要等引擎和模型一起支持。

## 动手练习

下面的"预期"是本机实测。`07_paged_kv.py` 有固定随机种子，只改一个参数重跑应得到完全相同的数字（改了其他参数则以 ±2% 为容差）；`07_serving_memory.py` 是纯算术。

**练习 1：KV 池大小与抢占。** 把 `07_paged_kv.py` 的 `NUM_BLOCKS` 从 4096 降到 2048、1024，记录 `cont+paged` 的抢占次数和吞吐。**预期：**抢占 91 → 185 → 250，吞吐 4447 → 3180 → 2045 tok/s。

<details markdown="1"><summary>参考解答</summary>

`cont+reserve` 的并发上限降到 16、8，吞吐 2637 → 1601 → 895。1024 块时 `cont+paged+apc` 也开始频繁抢占（1781 次）：缓存块和运行中请求抢同一个池。这正是生产里"日志频繁 preempted → 先看 KV 池"的原因。

顺带可以试块大小：保持总槽位 65,536 不变，把 `BLOCK, NUM_BLOCKS` 改成 `64, 1024`，`cont+paged` 的利用率从 98.4% 降到 95.1%（每个请求最后一块平均浪费半块），吞吐 4447 → 4374 tok/s；前缀命中率仍是 61%，因为系统提示长度 256/512/768 都是 64 的倍数。只改 `BLOCK` 不改 `NUM_BLOCKS` 会同时改变总容量，结论会被容量变化淹没。token 预算（`TOKEN_BUDGET` 512 / 8192）在这个线性成本模型里影响不大：TTFT 中位数 1.69 s / 1.39 s（2048 时 1.38 s），抢占 161 / 82 次。

</details>

**练习 2：前缀共享比例。** 把 `make_trace` 里的 `0.6` 改成 `0.0` 和 `0.9`，比较 `cont+paged` 和 `cont+paged+apc`。**预期：**0.0 时两者完全相同（4973 tok/s，命中 0%）；0.9 时命中率 68.8%，前缀缓存把吞吐从 3892 提到 5130 tok/s、抢占从 135 降到 0。

<details markdown="1"><summary>参考解答</summary>

命中率到不了 90%，因为每个请求还有自己独有的用户输入，而且只缓存满块。对照阿里云追踪的真实命中率 54%–62%：合成负载的共享比例设多少，结论就跟着变多少，读论文时要先看这个参数。

</details>

**练习 3：显存账本。** 在 `07_serving_memory.py` 里把上下文改成 $T = 65536$、KV 用 NVFP4，算 H100 SXM（80 GB）上最多几条序列；再把 GDN 状态改成 BF16（SGLang 的做法，`gdn_state_bytes(2)`），$T = 8192$、NVFP4 时最多几条？**预期：**85 条；487 条。

<details markdown="1"><summary>参考解答</summary>

$T=65536$：每序列 60 + 65536 × 6080 B / 2²⁰ = 60 + 380 = 440 MiB，36.89 GiB / 440 MiB → **85 条**。BF16 状态、$T=8192$：30 + 47.5 = 77.5 MiB → **487 条**（FP32 状态时 351 条，状态精度减半多出 39% 的并发）。这两个都是解析下界口径；按论文的 1.6–2.9 倍实际开销，真实可能只有约 30–55 条和 170–300 条。

</details>

**练习 4：CUDA graph 分桶。** 按 model runner V2 在 H100 上的默认解码图网格（上限 512），解码批有 130 条、257 条请求时分别重放哪个尺寸的图？填充浪费多少？如果把 `max_num_seqs` 设成 600 会怎样？**预期：**130 → 144（浪费 9.7%）；257 → 272（浪费 5.5%）。

<details markdown="1"><summary>参考解答</summary>

`07_serving_memory.py` 末尾照抄了 vLLM 的 `_walk_grid` 和 `decode_cudagraph_capture_grid`，真实输出：

```
[CUDA graph] model runner V2 解码图默认 48 个请求数：[1, 2, 3, 4, 5, 6, 8, 10] ... [448, 480, 512]
  解码批   3 条 -> 用   3 的图，填充 0 条空位（浪费 0.0%）
  解码批   7 条 -> 用   8 的图，填充 1 条空位（浪费 12.5%）
  解码批  37 条 -> 用  40 的图，填充 3 条空位（浪费 7.5%）
  解码批 130 条 -> 用 144 的图，填充 14 条空位（浪费 9.7%）
  解码批 257 条 -> 用 272 的图，填充 15 条空位（浪费 5.5%）
  解码批 513 条 -> 超过解码图上限 512，没有可用的解码图
```

128 到 352 之间步长是 16，所以 130 要补到 144；352 以后步长 32。网格越往上越稀，是因为大批次的单步时间长，补几条空位的相对代价小。`max_num_seqs = 600` 时，超过 512 条的解码步没有解码图；源码文档说更宽的解码批改用 prefill 图，而 H100 上 prefill 图默认也只到 512 token，所以这些步按 eager 执行（这一点是按源码文档推断，没有在真卡上验证）。要么把 `max_num_seqs` 设到 ≤ 512，要么调大 `max_decode_cudagraph_capture_requests`，代价是更多显存和更长的启动时间。

</details>

## 自检：你现在应该能

- 给出任意模型的 config.json，算出每 token KV 字节（$L_{\text{attn}} \times 2 \times H_{kv} \times d_h \times b$）和混合模型每序列的递归状态字节；例如说出 Qwen4-35B-A3B 为什么是 60 MiB/序列。
- 说出 vLLM V1 一个 `step()` 的五步，以及调度器、KV 管理器、model runner 各在哪个源文件。
- 解释为什么 V1 默认用重算而不是换出，FCFS 下抢占谁。
- 给定显存、权重、开销，算出 KV 池大小和某上下文长度下的最大并发，并说清楚这为什么只是下界。
- 看到"启动 OOM / 运行中 OOM / 频繁抢占"三种现象时，各说出先调哪个参数。

## 延伸阅读

- Woosuk Kwon et al. [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)（SOSP 2023）。
- vLLM 文档：[Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)、[Automatic Prefix Caching 设计](https://docs.vllm.ai/en/stable/design/prefix_caching/)。
- Aleksa Gordić. [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://vllm.ai/blog/2025-09-05-anatomy-of-vllm)（本篇讲解顺序的来源）。
- Lianmin Zheng et al. [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)（RadixAttention 在第 3 节）。
- Amey Agrawal et al. [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://arxiv.org/abs/2403.02310)。
- Yinmin Zhong et al. [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670)。
- Ruoyu Qin et al. [Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://arxiv.org/abs/2407.00079)。
- Yuhan Liu et al. [LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference](https://arxiv.org/abs/2510.09665)。
- Jiahao Wang et al. [KVCache Cache in the Wild: Characterizing and Optimizing KVCache Cache at a Large Cloud Provider](https://arxiv.org/abs/2506.02634)（USENIX ATC 2025）。
- DeepSeek-AI. DeepSeek-V4 技术报告 [arXiv 2606.19348](https://arxiv.org/abs/2606.19348) 第 3.5 节（混合注意力的 KV 布局与磁盘 KV）。
- Divakar Kumar Yadav et al. [Qwen4-35B-A3B on One H100](https://arxiv.org/abs/2612.17856)（引擎对比与 KV/状态内存模型）。
- vLLM 文档：[Optimization and Tuning](https://docs.vllm.ai/en/latest/configuration/optimization/)（抢占、chunked prefill、`gpu_memory_utilization`）、[Data Parallel Deployment](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/)、[Expert Parallel Deployment](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/)、[Disaggregated Prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/)、[Structured Outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/)、[LoRA Adapters](https://docs.vllm.ai/en/latest/features/lora/)。
- [NIXL](https://github.com/ai-dynamo/nixl)；NVIDIA Dynamo [KV Router 设计](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/router/router-design)；llm-d [KV-Cache Indexer](https://llm-d.ai/docs/architecture/kv-management/kv-indexer)。
