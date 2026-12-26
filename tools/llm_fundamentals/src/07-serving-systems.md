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
- 生产数据：真实负载里前缀到底能复用多少。

读完你能读懂 vLLM / SGLang 的调度和 KV 管理代码，能估算一个模型在一张卡上能并发多少请求，并能判断一篇推理系统论文改的是哪一层。

预计用时：阅读 4–5 小时，动手 6–8 小时（模拟器 + 练习）。按一个月的学习计划，安排 2 天。

讲解顺序参考 vLLM 官方博客 Aleksa Gordić 的 [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://vllm.ai/blog/2025-09-05-anatomy-of-vllm)：先看引擎的一次 `step()`（调度 → 前向 → 后处理），再在这个循环上逐个加功能。没有机器学习背景的读者，先读 [机器学习从零开始](01a-ml-basics.md) 和 [总览](00-overview.md)。

## 先算账：一个请求占多少 KV

每个 token 在每个有 KV 缓存的层里存一个 K 向量和一个 V 向量：

$$
\text{每 token 的 KV 字节数} = \underbrace{L_{\text{kv}}}_{\text{有 KV 的层数}} \times 2 \times \underbrace{H_{\text{kv}}}_{\text{KV 头数}} \times \underbrace{d}_{\text{head\_dim}} \times \underbrace{b}_{\text{每元素字节}}
$$

两个例子（Qwen4 数字来自部署分析论文 [arXiv 2612.17856](https://arxiv.org/abs/2612.17856) 第 2 节和第 5.1 节）：

| 模型 | 有 KV 的层 | KV 头 × head_dim | 每 token KV | 每条序列的固定状态 |
|---|---|---|---|---|
| Qwen4-35B-A3B（2026-12） | 40 层里 10 层 QSA 稀疏注意力；30 层 Gated DeltaNet 无 KV | 2 × 256 | BF16：10×2×2×256×2 = 20,480 B（论文表 1 连同 QSA 索引器的键为每 1K token 20.3 MiB）；NVFP4（含 FP8 索引器键）：约 5.9 KiB | GDN 递归状态 FP32 60 MiB |
| Llama-3.1-8B（对照） | 32 | 8 × 128 | BF16：32×2×8×128×2 = 131,072 B（128 KiB） | 无 |

Qwen4 每 token 的 KV 只有 Llama-3.1-8B 的 1/6（BF16）到 1/22（NVFP4），但每条序列有一块与长度无关的 60 MiB 状态。这两种内存要用不同的方式管理：KV 按 token 增长，用块分配；状态按序列固定，用定长槽位分配。DeepSeek-V4 的技术报告（[arXiv 2606.19348](https://arxiv.org/abs/2606.19348) 第 3.5 节）里是同样的结构：压缩后的 CSA/HCA KV 用常规的分块 KV 缓存，滑动窗口（SWA）的 KV 和尚未凑满压缩块的尾部 token 当作"状态"，放在按序列预分配的定长状态缓存里。本篇先讲按 token 增长的那部分，最后回到混合模型。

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

一个 3 万 token 的提示如果一步做完，这一步会非常长，所有正在解码的请求这一步都拿不到新 token，输出出现明显卡顿。chunked prefill 把长提示切成若干块，每步只处理一块，和解码请求放在同一批次里。Sarathi-Serve（[arXiv 2403.02310](https://arxiv.org/abs/2403.02310)，OSDI 2024）提出这种"不暂停正在进行的解码"的调度（stall-free scheduling），自述在单张 A100 上服务 Mistral-7B 的容量比 vLLM（当时版本）高 2.6 倍。在 vLLM V1 里它不是一个单独的模式，而是 token 预算的自然结果：预算不够就只算一部分提示。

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

<div class="callout prod"><strong>生产中怎么做：</strong>
<ul>
<li><strong>vLLM V1 的进程结构</strong>（<a href="https://docs.vllm.ai/en/latest/design/arch_overview/">架构文档</a>）：API 服务进程（HTTP、分词、流式返回）通过 ZMQ 与引擎核心（EngineCore）进程通信；引擎核心跑调度器和 KV 缓存管理，是一个持续调度的忙循环；每张 GPU 一个 worker 进程，负责加载权重、执行前向，内部由 model runner 准备输入（块表、slot mapping、注意力元数据）并在非 eager 模式下重放 CUDA Graph。例：<code>vllm serve -tp=4</code> 是 1 个 API 服务 + 1 个引擎核心 + 4 个 worker 共 6 个进程。异步调度（async scheduling）让 CPU 在 GPU 执行第 N 步时调度第 N+1 步。前缀缓存默认开启（vLLM 源码 <code>CacheConfig.enable_prefix_caching</code> 默认 <code>True</code>，可用 <code>--no-enable-prefix-caching</code> 关闭；少数不支持的模型或配置下引擎会自动关掉）。</li>
<li><strong>SGLang 的进程结构</strong>（源码 <code>sglang/srt/entrypoints/engine.py</code> 中 <code>Engine</code> 类的注释）：HTTP 服务、Engine 和 TokenizerManager 在主进程；TokenizerManager 分词并把请求发给 Scheduler 子进程；Scheduler 负责组批、KV 分配（RadixAttention）和 GPU 执行；DetokenizerManager 把输出 token 转回文本流式返回。进程间用 ZMQ。</li>
<li><strong>混合架构的 KV 管理</strong>：Qwen4-35B-A3B 部署分析显示，在单张 H100 NVL 上并发上限由"每序列的递归状态 + 每 token 的 KV"以及各引擎自己的准入限制共同决定；NVFP4 KV 池能放的 token 是 BF16 的 2.1 倍，解码吞吐只差几个百分点（所以 KV 精度主要是容量选择）；混合模型的前缀缓存需要保存状态检查点，投机解码要能回滚递归状态；在共享前缀负载、64 并发时前缀缓存把吞吐提高到 2.5 倍；vLLM 在 64 并发对话负载上达到 4,050 output tokens/s。DeepSeek-V4 同样把 SWA 和未压缩尾部当作定长状态单独分配。</li>
<li><strong>调参的几个旋钮</strong>：<code>max_num_batched_tokens</code>（每步 token 预算，越大吞吐越高但单步越长）、<code>max_num_seqs</code>（并发上限）、<code>gpu_memory_utilization</code>（留给 KV 的显存比例）、<code>--scheduling-policy</code>（fcfs / priority）、<code>--prefix-caching-hash-algo</code>、KV 精度。抢占频繁时先看 KV 池是否太小。</li>
</ul></div>

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>在一张 GPU 上安装 vLLM，按 <a href="https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/">Automatic Prefix Caching</a> 文档启动一个小模型（例如 Qwen3 系列的小尺寸模型；单张 H100 上的 Qwen4-35B-A3B 配方见 <a href="https://github.com/divakar-yadav/qwen4-h100-serving">qwen4-h100-serving</a>）。观察：(1) 启动日志里的 KV cache 块数与"最大并发"估计，与本篇公式算出的每 token 字节数对照；(2) 用 <code>vllm bench serve</code> 在共享前缀负载下开关前缀缓存，对比吞吐和 TTFT，以及 <code>/metrics</code> 里的前缀缓存命中率；(3) 把 <code>gpu_memory_utilization</code> 调低，观察抢占计数上升和吞吐下降；(4) 改变 <code>max_num_batched_tokens</code>，观察 TTFT 与每 token 延迟（ITL）的取舍。</div>

## 读论文时怎么定位

推理服务论文大致改在下面某一层，先判断它在哪层，再找它的对照基线：

- **KV 内存管理**（分页、混合模型的多种 KV、KV 量化/压缩、分层卸载）：看利用率和能放下的并发数，看是否兼容前缀缓存、投机解码、CUDA Graph。对照基线应是 vLLM V1 / SGLang 的当前版本，而不是两三年前的版本。
- **单机调度**（token 预算、chunked prefill、优先级、抢占、缓存感知调度）：看在 TTFT 和 TPOT 的 SLO 约束下的有效吞吐（goodput），而不是只看峰值吞吐；看负载是不是合成的。阿里云的追踪表明，合成负载常把前缀命中率高估到 80% 以上，真实是 54%–62%。
- **集群层**（PD 分离、KV 池、路由、自动扩缩容）：看 KV 传输的带宽假设（RDMA、NVLink 还是普通以太网），看长短请求混合时的表现，看过载时的行为（Mooncake 专门讨论了拒绝策略）。
- **工作负载刻画**（追踪分析）：这类论文给其他论文提供"真实输入"，看追踪的来源、时长、有没有多轮和请求类型信息。

离生产的距离：能作为 vLLM/SGLang 的插件或 connector 落地（如 LMCache）的，离生产最近；要求改注意力 kernel 或模型结构的，要等引擎和模型一起支持。

## 动手练习

下面的"预期"是本机实测（同一条请求流，只改一个参数）。

1. **块大小（保持总槽位 65,536 不变）**：把 `BLOCK, NUM_BLOCKS` 改成 `64, 1024`。实测：`cont+paged` 的 KV 利用率从 98.4% 降到 95.1%（最后一块平均浪费半块，块越大浪费越多），吞吐 4447 → 4374；前缀命中率不变（61%），因为这里的系统提示长度 256/512/768 恰好都是 64 的倍数。再把系统提示长度改成不是 64 的倍数（如 300），观察命中率下降：只缓存满块。注意：只改 `BLOCK=4` 而不改 `NUM_BLOCKS` 会把总容量缩小 4 倍，结论会被容量变化淹没。
2. **KV 池大小与抢占**：把 `NUM_BLOCKS` 从 4096 降到 2048、1024。实测 `cont+paged`：抢占 91 → 185 → 250，吞吐 4447 → 3180 → 2045；`cont+reserve` 的并发上限降到 16、8，吞吐 2637 → 1601 → 895。池子很小时 `cont+paged+apc` 也开始频繁抢占（1024 块时 1781 次）：缓存块和运行中请求抢同一个池。
3. **token 预算**：把 `TOKEN_BUDGET` 改成 512 和 8192。实测 `cont+paged` 的 TTFT 中位数 1.69 s / 1.39 s（2048 时 1.38 s），抢占 161 / 82 次。这个成本模型里每 token 成本是线性的，所以差别不大；把 `STEP_FIXED_MS` 调大（每步固定开销更贵），小预算的劣势会放大。真实 GPU 上 prefill 的每 token 成本随批次变化，这正是需要实测调参的原因。
4. **前缀共享比例**：把 `make_trace` 里的 `0.6` 改成 `0.0` 和 `0.9`。实测：0.0 时两种 paged 策略完全相同（4973 tok/s，命中 0%）；0.9 时命中率 68.8%，前缀缓存把吞吐从 3892 提到 5130、抢占从 135 降到 0。命中率到不了 90%，因为每个请求还有自己独有的用户输入。对照阿里云追踪的 54%–62%，想一想你的服务更像哪种负载。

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
