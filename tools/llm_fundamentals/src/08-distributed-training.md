---
title: 分布式训练：数据、张量、流水线、专家与序列并行
desc: 一张卡放不下也算不完：集合通信、ZeRO/FSDP、张量并行、流水线并行、上下文并行，以及 DeepSeek-V3/V4 实际怎么切
date: 2026/12/26
---

**这一篇解决什么问题**：一个 600B 级别的模型，模型状态就要上 TB 显存，单卡 80 GB 放不下；就算放得下，14.8T token 的训练量一张卡要跑几百年。这一篇讲清楚把训练拆到几千张 GPU 上的五种切法——每种切的是什么、每步要通信多少字节、通信落在哪条链路上——以及前沿实验室把它们组合起来的实际布局。

**读完能做什么**：给定模型大小和集群（每节点几卡、NVLink/InfiniBand 带宽），算出每卡显存、选出数据并行（Data Parallelism，DP）、张量并行（Tensor Parallelism，TP）、流水线并行（Pipeline Parallelism，PP）、专家并行（Expert Parallelism，EP）、上下文并行（Context Parallelism，CP）的组合，并能看懂 Megatron、FSDP、DeepSeek 技术报告里的并行配置。

**预计用时**：约 7 小时（阅读 3 小时 + 动手 4 小时，含 4 个练习和读 DeepSeek-V3 报告 §3）。前置：[训练怎么跑起来的](03-training.md)（参数/梯度/优化器状态是什么）；如果“梯度”“反向传播”还陌生，先看 [机器学习最小基础](01a-ml-basics.md)。

讲解顺序参考 Hugging Face 的 [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)：先单卡显存，再 DP → ZeRO → TP → CP → PP → EP，最后组合。生产例子用 DeepSeek-V3/V4 技术报告。

## 1. 为什么一张卡不够：先算账

[第 03 篇](03-training.md) 讲过，用 Adam 优化器做 bf16 混合精度训练时，每个参数要存：

| 内容 | 精度 | 每参数字节 |
|---|---|---|
| 参数（前向/反向用） | bf16 | 2 |
| 梯度 | bf16 | 2 |
| fp32 主参数副本 + Adam 一阶矩 m + 二阶矩 v | fp32 ×3 | 12 |

所以“模型状态”占

$$M_\text{state} = (2 + 2 + 12)\,\Psi = 16\,\Psi \text{ 字节}$$

$\Psi$ 是参数个数。这还不含激活（activation，前向时为反向保留的中间张量），激活随 batch 和序列长度增长。

- 70B 稠密模型：$16 \times 70\times10^9 = 1120$ GB，是 14 张 80 GB 卡的总量。
- DeepSeek-V3（671B 总参数）：约 10.7 TB。

算力也不够：训练一个 token 约需 $6 \times$ 激活参数量 次浮点运算（前向 2、反向 4，见 [第 03 篇](03-training.md)）。DeepSeek-V3 每 token 激活 37B，训练 14.8T token，总计约 $6 \times 37\times10^9 \times 14.8\times10^{12} \approx 3.3\times10^{24}$ FLOPs。单张 H800 就算以 400 TFLOP/s 跑满，也要约 260 年。

所以必须同时切两样东西：**存储**（参数、梯度、优化器状态、激活）和**计算**（batch、层、矩阵、序列、专家）。每种并行就是选一个维度去切，代价是通信。

## 2. 集合通信：所有并行方式的底层原语

GPU 之间的数据交换几乎都用四五个“集合通信”（collective communication）原语，由 NCCL（NVIDIA Collective Communications Library）实现。设 $N$ 个 rank（进程，通常一卡一个），每个 rank 有一个长度为 $S$ 字节的张量：

| 原语 | 输入 → 输出 | 典型用途 |
|---|---|---|
| all-reduce | 每个 rank 的 $x_r$ → 每个 rank 都得到 $\sum_r x_r$ | DP 梯度同步、TP 层输出求和 |
| reduce-scatter | 求和后切成 $N$ 块，rank $r$ 只拿第 $r$ 块 | ZeRO 梯度分片 |
| all-gather | 每个 rank 一块 → 每个 rank 拿到拼好的全部 | ZeRO-3 取回参数、序列并行 |
| all-to-all | rank $r$ 把第 $j$ 块发给 rank $j$（转置） | MoE 分发 token、Ulysses |
| send/recv | 点对点 | 流水线并行传激活 |

<figure>
<svg viewBox="0 0 640 210" width="100%" xmlns="http://www.w3.org/2000/svg" font-size="12">
<text x="10" y="18">ring all-reduce（4 个 rank，数据切 4 块）＝ reduce-scatter（3 步）＋ all-gather（3 步）</text>
<g font-size="11">
<rect x="20" y="40" width="130" height="60" rx="6" fill="#e3f2fd"/><text x="85" y="62" text-anchor="middle">rank 0</text><text x="85" y="82" text-anchor="middle">块 a0 b0 c0 d0</text>
<rect x="180" y="40" width="130" height="60" rx="6" fill="#e3f2fd"/><text x="245" y="62" text-anchor="middle">rank 1</text><text x="245" y="82" text-anchor="middle">块 a1 b1 c1 d1</text>
<rect x="340" y="40" width="130" height="60" rx="6" fill="#e3f2fd"/><text x="405" y="62" text-anchor="middle">rank 2</text><text x="405" y="82" text-anchor="middle">块 a2 b2 c2 d2</text>
<rect x="500" y="40" width="130" height="60" rx="6" fill="#e3f2fd"/><text x="565" y="62" text-anchor="middle">rank 3</text><text x="565" y="82" text-anchor="middle">块 a3 b3 c3 d3</text>
<path d="M150 70 L180 70 M310 70 L340 70 M470 70 L500 70" stroke="#333" marker-end="url(#ar)"/>
<path d="M565 100 L565 120 L85 120 L85 100" fill="none" stroke="#333" marker-end="url(#ar)"/>
</g>
<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10z"/></marker></defs>
<text x="20" y="150">每一步：每个 rank 把一块（S/N 字节）发给右邻居，同时从左邻居收一块并累加。</text>
<text x="20" y="170">3 步后每个 rank 各持有一块的完整和（reduce-scatter 完成）；再传 3 步把完整块分发给所有人（all-gather）。</text>
<text x="20" y="190">每个 rank 总发送量 = 2(N−1) × S/N，与 N 几乎无关 → 带宽最优。</text>
</svg>
<figcaption>图 1：ring all-reduce。每条链路同时在用，总发送量 2(N−1)/N·S。</figcaption>
</figure>

ring all-reduce 的耗时下界（[NCCL 性能文档](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)）：

$$t_\text{all-reduce} = \frac{S}{B}\cdot\frac{2(N-1)}{N}$$

- $S$：张量字节数；$B$：每个 rank 对外的单向带宽（字节/秒）；$N$：rank 数。
- reduce-scatter 和 all-gather 各占一半：$t = \frac{S}{B}\cdot\frac{N-1}{N}$。
- NCCL 报告两个数：algbw $= S/t$；busbw $=$ algbw $\times \frac{2(N-1)}{N}$（all-reduce），busbw 才能和硬件峰值带宽比。

**带宽数字**（决定哪种并行放在哪条链路上）：

| 链路 | 带宽 | 来源 |
|---|---|---|
| H100 NVLink（第四代，节点内） | 900 GB/s（双向合计） | [NVIDIA H100 页面](https://www.nvidia.com/en-us/data-center/h100/) |
| H800 NVLink（DeepSeek 报告给出的数字） | 160 GB/s | DeepSeek-V3 报告 §3.2.2 |
| InfiniBand（节点间，每卡一张 400 Gb/s NIC） | 50 GB/s | DeepSeek-V3 报告 §3.2.2 |

节点内比节点间快 3–18 倍。这个差距决定了后面几乎所有布局选择：**通信最频繁的并行（TP、EP 的一部分）放节点内，最稀疏的（DP、PP）跨节点。**

我们在 CPU 上用 gloo 后端起 4 个进程，手写 ring all-reduce 和内置结果对比（[08_parallel_sim.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/08_parallel_sim.py)）：

```python
def ring_all_reduce(x):                       # x: [n]
    r, N = dist.get_rank(), dist.get_world_size()
    chunks = list(x.clone().chunk(N))         # N 块，每块 [n/N]
    right, left = (r + 1) % N, (r - 1) % N
    for s in range(N - 1):                    # reduce-scatter
        send_idx, recv_idx = (r - s) % N, (r - s - 1) % N
        buf = torch.empty_like(chunks[recv_idx])
        req = dist.isend(chunks[send_idx].contiguous(), right)
        dist.recv(buf, left); req.wait()
        chunks[recv_idx] = chunks[recv_idx] + buf
    for s in range(N - 1):                    # all-gather
        send_idx, recv_idx = (r + 1 - s) % N, (r - s) % N
        buf = torch.empty_like(chunks[recv_idx])
        req = dist.isend(chunks[send_idx].contiguous(), right)
        dist.recv(buf, left); req.wait()
        chunks[recv_idx] = buf
    return torch.cat(chunks)
```

真实输出（M 系列 Mac，4 进程）：

```
[集合通信] rank0 的 x = [0.0, 1.0, 2.0, 3.0]
  all_reduce(sum)      -> [60.0, 64.0, 68.0, 72.0]
  all_gather           -> [[0.0, 1.0, 2.0, 3.0], [10.0, 11.0, 12.0, 13.0], [20.0, ...], [30.0, ...]]
  reduce_scatter rank0 -> [60.0] （= all_reduce 结果的第 0 块）
  手写 ring all-reduce 与内置结果最大误差 = 3.81e-06
  每个 rank 发送元素数 = 1572864，理论 2(N-1)/N*n = 1572864
[带宽] gloo 本机 16MB all-reduce: 15.8 ms，algbw 1.06 GB/s，busbw 1.59 GB/s
```

发送量和公式完全一致；误差来自浮点加法顺序不同。本机 gloo 走回环 TCP，只有约 1.6 GB/s，仅用来验证语义；这一行的耗时和带宽随机器负载每次运行都会变化，只看量级。

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>在 8×H100 节点上把脚本后端换成 <code>nccl</code>、张量放到 <code>cuda</code>，并跑 <code>nccl-tests</code> 的 <code>all_reduce_perf -b 8 -e 4G -f 2 -g 8</code>，记录节点内与跨节点的 busbw，填入上表。</div>

## 3. 数据并行（DP / DDP）

**做法**：每张卡放完整模型副本，各自吃不同的数据（batch 的一部分），反向后对梯度做一次 all-reduce 取平均，然后每张卡做同样的优化器更新，参数保持一致。PyTorch 的实现叫 DDP（DistributedDataParallel）。

**为什么是对的**：损失是 batch 内各样本损失的平均，梯度是线性的，所以“各卡本地梯度的平均”= “全量 batch 的梯度”。脚本验证：

```
[数据并行] all-reduce 平均梯度 vs 全量 batch 梯度 最大误差 = 1.40e-09
```

**通信量**：每步一次梯度 all-reduce，每卡发送约 $2\Psi \times 2$ 字节（bf16 梯度）。DDP 把梯度按桶（默认 25 MB）分组，反向算完一个桶就发一个桶，和还没算完的层的反向重叠（Ultra-Scale Playbook 的 DP 一节有时间线图）。

**问题**：显存一点没省，每卡仍是 $16\Psi$。

## 4. ZeRO 与 FSDP：把 DP 里的冗余切掉

DP 的 $N_d$ 个副本存的优化器状态、梯度、参数完全相同。ZeRO（Zero Redundancy Optimizer，[Rajbhandari et al. 2020](https://arxiv.org/abs/1910.02054)）按阶段把它们切成 $N_d$ 份，每卡只负责 $1/N_d$：

| 阶段 | 切什么 | 每卡模型状态 | 每步通信（相对 DP） |
|---|---|---|---|
| DP | 不切 | $2\Psi + 2\Psi + 12\Psi$ | all-reduce 梯度 ≈ $2\Psi$ 量级 |
| ZeRO-1 | 优化器状态 | $2\Psi + 2\Psi + \frac{12\Psi}{N_d}$ | reduce-scatter 梯度 + all-gather 参数，同 DP |
| ZeRO-2 | + 梯度 | $2\Psi + \frac{2\Psi + 12\Psi}{N_d}$ | 同 DP |
| ZeRO-3 / FSDP | + 参数 | $\frac{16\Psi}{N_d}$ | 前向、反向各 all-gather 一次参数 + reduce-scatter 梯度 ≈ 1.5× DP |

ZeRO-1 流程：反向后不做 all-reduce，改做 reduce-scatter——每卡只拿到自己那 $1/N_d$ 参数的梯度和；用自己那份优化器状态更新那份 fp32 参数；再 all-gather 一次 bf16 参数，让所有卡拿到新参数。reduce-scatter + all-gather 的总量正好等于一次 all-reduce，所以**ZeRO-1/2 省显存不加通信**。

ZeRO-3 连参数都切：每一层前向前 all-gather 该层参数，用完立刻丢；反向时再 gather 一次。多出来的通信靠“预取”（prefetch）和计算重叠：算第 $n$ 层时提前拉第 $n+1$ 层的参数。PyTorch 的 FSDP（Fully Sharded Data Parallel）就是 ZeRO-3 的实现。

脚本里的计算器（只算模型状态，不含激活）：

```
[ZeRO 每卡显存，仅模型状态，GB]  (2+2+12 字节/参数)
      模型   DP      DDP   ZeRO-1   ZeRO-2   ZeRO-3
      7B    8    112.0     38.5     26.2     14.0
      7B   64    112.0     29.3     15.5      1.8
     70B    8   1120.0    385.0    262.5    140.0
     70B   64   1120.0    293.1    155.3     17.5
```

结论：ZeRO-1/2 有地板（bf16 参数 + 梯度不会被切），70B 在 64 卡 ZeRO-1 下每卡仍要 293 GB，放不下。ZeRO-3 能放下，但每层都要跨 64 卡 all-gather，跨节点时会被 50 GB/s 的 IB 卡住。这就是还需要 TP 和 PP 的原因：它们把**单层**的参数切小，而不是靠通信临时拼回来。

激活不能被 ZeRO 切：每个 DP rank 吃的数据不同，激活本来就不重复。

## 5. 张量并行（TP）：把一个矩阵乘切到几张卡上

Megatron-LM（[Shoeybi et al. 2019](https://arxiv.org/abs/1909.08053)）的做法。先看 MLP：$Y = \text{GELU}(X W_1)\, W_2$，其中

- $X$: [T, d]（T 个 token，隐藏维 d）
- $W_1$: [d, ff]，$W_2$: [ff, d]，ff 通常是 d 的 3–4 倍

**$W_1$ 按列切**：rank $r$ 拿 $W_1^{(r)}$: [d, ff/N]，算 $H^{(r)} = \text{GELU}(X W_1^{(r)})$: [T, ff/N]。GELU 是逐元素的，所以每卡只对自己那几列做激活，**不需要通信**。

**$W_2$ 按行切**：rank $r$ 拿 $W_2^{(r)}$: [ff/N, d]，算 $Y^{(r)} = H^{(r)} W_2^{(r)}$: [T, d]。矩阵乘按内维拆开就是求和：$Y = \sum_r Y^{(r)}$，所以最后**一次 all-reduce** 得到完整输出。

<figure>
<svg viewBox="0 0 640 200" width="100%" xmlns="http://www.w3.org/2000/svg" font-size="11">
<rect x="10" y="70" width="60" height="50" fill="#eceff1" stroke="#555"/><text x="40" y="99" text-anchor="middle">X [T,d]</text>
<text x="40" y="140" text-anchor="middle">各卡相同</text>
<g><rect x="110" y="40" width="30" height="110" fill="#bbdefb" stroke="#555"/><rect x="140" y="40" width="30" height="110" fill="#f8bbd0" stroke="#555"/><rect x="170" y="40" width="30" height="110" fill="#c8e6c9" stroke="#555"/><rect x="200" y="40" width="30" height="110" fill="#ffe0b2" stroke="#555"/>
<text x="170" y="30" text-anchor="middle">W1 按列切：每卡 [d, ff/4]</text></g>
<text x="285" y="99" text-anchor="middle">GELU</text><text x="285" y="115" text-anchor="middle">（本地）</text>
<g><rect x="330" y="40" width="110" height="27" fill="#bbdefb" stroke="#555"/><rect x="330" y="67" width="110" height="27" fill="#f8bbd0" stroke="#555"/><rect x="330" y="94" width="110" height="27" fill="#c8e6c9" stroke="#555"/><rect x="330" y="121" width="110" height="27" fill="#ffe0b2" stroke="#555"/>
<text x="385" y="30" text-anchor="middle">W2 按行切：每卡 [ff/4, d]</text></g>
<text x="500" y="90" text-anchor="middle">4 份部分和 [T,d]</text>
<text x="500" y="110" text-anchor="middle" fill="#c62828">all-reduce（唯一一次）</text>
<rect x="560" y="70" width="60" height="50" fill="#eceff1" stroke="#555"/><text x="590" y="99" text-anchor="middle">Y [T,d]</text>
<text x="320" y="185" text-anchor="middle">注意力同理：Q/K/V 投影按头切（列切），每卡算自己那几个头，输出投影 W_O 行切，最后一次 all-reduce</text>
</svg>
<figcaption>图 2：Megatron 张量并行的 MLP。前向每个子层 1 次 all-reduce，反向再 1 次。</figcaption>
</figure>

如果顺序反过来（$W_1$ 按行切），每卡算出的是 $XW_1$ 的部分和，必须先求和才能过 GELU（非线性函数不能拆到求和里），多一次通信。脚本把两种都跑了：

```
[张量并行] W1 列切 (64, 64), W2 行切 (64, 64); all-reduce 后与完整 MLP 最大误差 = 1.43e-06
  反例：W1 行切后直接过 GELU 再求和，误差 = 1.02e+00（错误）
```

**注意力**：Q/K/V 投影按头切，每卡只算 $h/N$ 个头的注意力（头之间互不依赖），输出投影 $W_O$ 行切，再一次 all-reduce。所以 TP 度数不能超过头数；用 GQA 时还受 KV 头数限制。

**通信量**：每个 transformer 层前向 2 次 all-reduce（注意力后、MLP 后），反向 2 次，每次 $T \times d$ 个激活。它在**关键路径上**——下一层要等它完成——很难和计算重叠，所以 TP 几乎总是限制在一个 NVLink 域（8 卡）内。

**序列并行（Sequence Parallelism，SP）**：TP 之外的 LayerNorm、dropout 仍在每卡上存完整 [T, d] 激活。Megatron 的 SP 把这些部分沿序列维切开，把 all-reduce 拆成 reduce-scatter + all-gather（总量不变），省下这部分激活显存。名字容易和下一节的上下文并行混淆：这里的 SP 必须和 TP 一起用。

## 6. 上下文并行（CP）：序列太长时切序列

1M token 的序列，光一层的激活就放不下一张卡。上下文并行（Context Parallelism，CP）把一条序列切成 $N$ 段，每卡一段。MLP、LayerNorm 对每个 token 独立，天然可切；麻烦在注意力——每个 query 要看到所有之前的 key/value。两种主流做法：

**Ring Attention**（[Liu et al. 2023](https://arxiv.org/abs/2310.01889)）：每卡保留自己的 Q 段，把 K/V 段沿环传 $N-1$ 圈；每收到一段就用 [FlashAttention](06-flashattention.md) 的在线 softmax 累加，同时异步传下一段，通信藏在计算后面。因果掩码下前段 token 要算的少、后段多，直接按顺序切会负载不均；常用 zig-zag 切法（每卡拿一前一后两段）平衡。

**DeepSpeed-Ulysses**（[Jacobs et al. 2023](https://arxiv.org/abs/2309.14509)）：进注意力前做一次 all-to-all，把“每卡 N/P 个 token、全部头”转成“每卡全部 token、h/P 个头”；算完注意力再 all-to-all 换回来。据论文分析，每个 transformer 层的每链路通信量是 $4Nh/P$（N 序列长、h 隐藏维、P 卡数），序列和卡数等比增加时通信量不变。限制：并行度不能超过头数。

生产里两者常组合（节点内 Ulysses、节点间 Ring）。DeepSeek-V4 的压缩注意力（CSA/HCA，见 [第 11 篇](11-kv-compression.md)）需要连续 $m$ 个 KV 才能压成一条，跨 CP 边界会被切断。据 V4 报告 §3.4.3，他们用两阶段通信：先把每个 rank 最后 $m$ 个未压缩 KV 发给下一个 rank，再 all-gather 各 rank 压缩后的 KV。

## 7. 流水线并行（PP）：按层切

把 $L$ 层分成 $p$ 段（stage），每卡放一段，激活在相邻卡之间点对点传递。每次传的只是边界上的一个 [micro_batch, seq, d] 张量，通信量小，适合跨节点。

问题是**气泡**（bubble）：第 1 段算完第一个 micro-batch 交给第 2 段之前，后面的卡都在等。把 batch 切成 $m$ 个微批次（micro-batch） 让流水线填满，空闲时间占比为

$$\text{bubble} = \frac{p-1}{m+p-1}$$

- $p$：流水线段数；$m$：每步的 micro-batch 数。
- 推导：每段做 $m$ 份工作，但第一份要等前面 $p-1$ 段，最后一份之后还要等后面 $p-1$ 段的反向，总长 $(m+p-1)$ 份工作时间，其中 $p-1$ 份是空的。
- 例：$p=8, m=32$ 时气泡 17.9%；$m=8$ 时 46.7%。
- 注意口径：Megatron 论文（Narayanan et al. 2021 §2.2）把气泡写成相对“理想计算时间”的比例 $\frac{p-1}{m}$，分母不含气泡本身；本文和动画用的是占**总时长**的比例。两者在 $m \gg p$ 时接近。

两种基础调度：

- **GPipe**：所有 micro-batch 先全部前向，再全部反向。每段要同时保留 $m$ 份激活。
- **1F1B**（one forward one backward）：预热几个前向后，前向和反向交替。气泡大小和 GPipe 一样，但每段最多同时保留 $p$ 份激活，显存与 $m$ 无关，所以可以把 $m$ 加大来压气泡。

<div class="viz" id="viz-08-bubble"></div>

改 $p$、$m$ 观察：动画中的模拟气泡占比与公式一致。

**交错（interleaved）1F1B**：每卡放 $v$ 段不连续的层（例如卡 0 放第 1、5 层，卡 1 放 2、6 层），每段更短，气泡时间缩小为原来的 $1/v$（论文给出的比例为 $\frac{1}{v}\cdot\frac{p-1}{m}$），代价是点对点通信多 $v$ 倍（Megatron-LM 的实现，见 [Narayanan et al. 2021](https://arxiv.org/abs/2104.04473)）。

**DualPipe（DeepSeek-V3）**：V3 的跨节点专家并行让计算与通信之比接近 1:1。据 V3 报告 §3.2.1，DualPipe 的要点是：

1. 把一对前向块和反向块各拆成注意力、all-to-all 分发、MLP、all-to-all 合并四部分，反向再拆成“对输入求导”和“对权重求导”（来自 ZeroBubble），重新排布，让一个块的计算覆盖另一个块的通信，并手调 GPU 的流式多处理器（Streaming Multiprocessor，SM，GPU 上独立调度的计算单元）分给通信与计算的比例；
2. 从流水线两端同时喂 micro-batch（双向）。

报告 Table 2 的对比：1F1B 气泡 $(PP-1)(F+B)$；DualPipe 为 $(\frac{PP}{2}-1)(F\&B + B - 3W)$，代价是每卡存两份参数、激活峰值 $PP+1$ 份。因为 V3 的 EP 很大，每卡上的参数不多，多一份副本可以接受。

## 8. 专家并行（EP）

MoE 模型（[第 09 篇](09-mixture-of-experts.md) 详讲）每层有几百个专家，每个 token 只用其中几个。EP 把不同专家放到不同卡上，用 all-to-all 把 token 送到它选中专家所在的卡（dispatch），算完再送回（combine）。和 TP 不同，EP 不切矩阵，只搬 token。非 MoE 部分（注意力）没被 EP 切，所以 EP 一般和 DP 共用同一批卡：同一组卡在注意力里是 DP，在 MoE 层里是 EP。

## 9. 组合起来：DeepSeek-V3 的实际布局

DeepSeek-V3 报告 §3.1–3.2 给出的配置：

- 2048 张 H800，每节点 8 卡，节点内 NVLink/NVSwitch，节点间 InfiniBand。
- **16 路 PP**（DualPipe）× **64 路 EP**（跨 8 个节点）× **ZeRO-1 DP**。
- 路由限制每个 token 最多发到 4 个节点，先走 IB 到目标节点上同编号的卡，再走 NVLink 转发到具体专家所在卡，IB 与 NVLink 传输重叠；只用 20 个 SM 就能跑满两种链路的带宽。
- 省显存：反向时重算 RMSNorm（归一化层）和 MLA（多头潜在注意力，Multi-head Latent Attention，见 [第 11 篇](11-kv-compression.md)）的上投影；参数的指数滑动平均（Exponential Moving Average，EMA，用于评估的平滑权重副本）放 CPU 内存；DualPipe 把最浅层（含 embedding）和最深层（含输出头）放在同一 PP rank，让多 token 预测（Multi-Token Prediction，MTP）模块与主模型共享这两部分参数和梯度。

报告的配置里没有列 TP。思路是：MoE 把大部分参数放进专家，专家用 EP 切；剩下的注意力等稠密部分足够小，用 PP + ZeRO-1 就能放下，从而避开 TP 在关键路径上的通信。

**DeepSeek-V4**（报告 §3.1、§3.4）在此基础上：

- EP 的分发/合并与专家计算融合成一个 kernel，把专家分成若干“波次”（wave），一波通信完成就开始算，同时传下一波（开源为 DeepGEMM 中的 MegaMoE）。报告给出的条件：峰值算力 $C$ 与互联带宽 $B$ 满足 $C/B \le 2d_\text{ff}$（$d_\text{ff}$ 为专家中间维，见 [第 09 篇 §6](09-mixture-of-experts.md)）时通信可被完全隐藏，V4-Pro 中 $2d_\text{ff} = 6144$ FLOPs/字节，即每 1 GB/s 带宽能藏住约 6.1 TFLOP/s 的计算。
- Muon 优化器要用整块梯度矩阵，不能像 Adam 那样逐元素切。V4 用“混合 ZeRO”：稠密参数按整矩阵分桶，用背包算法分到各 rank；MoE 参数按专家独立处理。
- 长上下文用上一节的两阶段 CP；把激活检查点扩展到张量级（可以逐个张量指定是否重算，见报告 §3）。

## 10. 布局怎么选：一个 70B 稠密模型的算例

用 Ultra-Scale Playbook 的三步：先放进显存，再凑够全局 batch，最后优化吞吐。设 64 张 H100 80GB（8 节点 × 8 卡），70B 稠密模型（80 层）：

1. **TP 放节点内**：TP=8，每卡宽度切 8 份。只用 TP8 + DP8 + ZeRO-1：bf16 参数 + 梯度 $= 4 \times 70/8 = 35$ GB，优化器 $12 \times 70 / 64 = 13.1$ GB，合计约 48 GB，剩 30 GB 给激活，序列一长就紧。
2. **加 PP**：TP8 × PP2 × DP4 + ZeRO-1：参数 + 梯度 17.5 GB，优化器 $12 \times 70 / (8\cdot2\cdot4)$ = 13.1 GB，约 31 GB；代价是气泡，需要 $m \ge 4p$ 左右。
3. **长序列**：再加 CP，每卡只存 $1/\text{CP}$ 的激活。

<div class="viz" id="viz-08-layout"></div>
<script src="/llm-fundamentals/assets/08-parallel.js"></script>

在上面的可视化里选 DP/TP/PP 和 ZeRO 阶段，看每卡持有哪几层、哪一份宽度、模型状态多少 GB。规则：TP 组不出节点；PP 跨节点；DP（含 ZeRO）在最外层。

## 11. 检查点、容错与 MFU

**检查点（checkpoint）**：几千卡跑几个月，硬件故障是常态（V4 报告 §4.2.3 还描述了检测到损失尖峰后自动回滚的机制）。容错的常见做法：

- **周期性分片检查点**：每卡只写自己的分片，并行写入（PyTorch Distributed Checkpoint，DCP）；异步版本先拷到 CPU 内存，训练继续，后台写盘。间隔按“写一次的开销”和“平均故障间隔内会丢多少步”权衡。
- **重切分恢复**：坏了几台机器后，用剩下的卡换一个并行布局（例如 DP 从 64 减到 56）从检查点读回，检查点格式要和布局解耦。
- **故障检测与回滚**：NCCL 超时、某卡变慢（straggler）、损失尖峰都要监控。V4 报告 §4.2.3 写到，单纯回滚不能阻止尖峰复发；他们的系统在检测到尖峰时自动短暂回滚，并临时启用 Anticipatory Routing（用 $\Delta t$ 步之前的参数算路由），过一段时间再切回正常训练。
- 检查点的体量：参数加优化器状态约 $16\Psi$ 字节，671B 模型约 10.7 TB，所以必须分片并行写。

**激活检查点**（activation checkpointing，也叫重算）：是另一回事，指反向时重算部分前向以省激活显存，见 [第 03 篇](03-training.md)。

**MFU**（Model FLOPs Utilization，模型 FLOPs 利用率）：

$$\text{MFU} = \frac{\text{每秒处理 token 数} \times 6N_\text{active}}{\text{GPU 数} \times \text{单卡峰值 FLOP/s}}$$

- $6N_\text{active}$：每 token 训练所需 FLOPs（不计注意力的平方项；长序列时要加上）；
- 只算模型“必须”做的运算，不算重算——重算多的实现不会因此显得更好。把重算也算进去的叫 HFU（Hardware FLOPs Utilization）。
- MFU 是比较不同并行配置的统一指标：气泡、TP 通信、等待 all-to-all 都会直接拉低它。

<div class="callout prod"><strong>生产中怎么做：</strong>
<ul>
<li>稠密模型：Megatron-Core / TorchTitan 风格的 TP（节点内）× PP（交错 1F1B）× DP（ZeRO-1 或 FSDP）× CP。FSDP2（PyTorch 原生）在中等规模下常直接替代 ZeRO-1+TP。</li>
<li>MoE 模型：以 EP 为主轴，TP 很小或不用（DeepSeek-V3：PP16 × EP64 × ZeRO-1）；通信重叠靠调度（DualPipe）和融合 kernel（V4 的 MegaMoE、DeepEP）。</li>
<li>长上下文：CP（Ring/Ulysses 组合），模型的注意力结构变了（V4 的压缩注意力）就要改 CP 的通信方式。</li>
<li>优化器换成 Muon 这类矩阵级优化器后，ZeRO 的切法要改（V4 的混合 ZeRO）。</li>
<li>强化学习后训练还要在训练布局与推理布局之间搬权重，见 <a href="../post-training-rl/">第 15 篇</a>。</li>
</ul></div>

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>用 TorchTitan 或 Megatron-Core 在 2×8 H100 上跑一个 8B 模型，对比 FSDP、TP8+DP2、TP4+PP2+DP2 三种布局的 MFU 与每卡显存。</div>

## 读论文时怎么定位

并行相关论文几乎都在改三件事之一：**切哪个维度**、**通信什么时候发**、**冗余存不存**。读的时候问：

- 它的通信量公式是什么？随序列长度、卡数、专家数怎么变？（例：Ulysses 声称 $O(N/P)$，Megatron SP 是 $O(N)$。）
- 通信落在哪条链路上（NVLink 还是 IB）？论文的测试集群带宽和你的一样吗？很多方法在 NVLink 全互联上好看，到 IB 上就不成立。
- 它省掉的气泡或通信，是不是被更多显存（DualPipe 两份参数）或更复杂的调度换来的？
- 和模型结构耦合吗？DualPipe 是为 1:1 的 EP 通信比设计的；V4 的 CP 是为压缩注意力设计的。换一个模型可能没意义。
- 离生产多远：有没有在千卡以上跑过完整预训练？有没有进 Megatron-Core / TorchTitan / DeepSpeed？

## 动手练习

1. 运行 `08_parallel_sim.py`，把 `WORLD` 改成 2 和 3（注意张量长度要能整除），确认手写 ring all-reduce 的发送量总是 $2(N-1)/N \cdot n$。**预期**：N=2 时为 $n$，N=3 时为 $\frac{4}{3}n$。
2. 用 `zero_memory()` 算 DeepSeek-V3（671B）在 2048 卡纯 ZeRO-3 下的每卡模型状态。**预期**：约 5.2 GB；然后思考为什么他们还是选了 PP+EP+ZeRO-1（提示：每层都要跨 2048 卡 all-gather）。
3. 在气泡动画里，固定 $p=8$，找出气泡低于 10% 所需的最小 $m$。**预期**：由 $(p-1)/(m+p-1)<0.1$ 得 $m > 63$，即 $m=64$。
4. 估算：H100 SXM 的 BF16 峰值，[NVIDIA 数据表](https://www.nvidia.com/en-us/data-center/h100/) 写 1979 TFLOP/s，但带星号表示“含 2:4 稀疏”，稠密训练要除以 2，即约 989 TFLOP/s。70B 模型在 64 卡上若测得每秒 140k token，MFU 是多少？**预期**：$140000 \times 6 \times 70\times10^9 / (64 \times 989\times10^{12}) \approx 93\%$——不可能，说明测量或公式有误；现实中 40%–55% 更常见，请反推对应吞吐。**预期**：MFU 40% 对应约 6.0 万 token/s，55% 对应约 8.3 万 token/s（$64\times989\times10^{12}\times\text{MFU}/(6\times70\times10^9)$）。

## 延伸阅读

- Hugging Face, [The Ultra-Scale Playbook: Training LLMs on GPU Clusters](https://huggingface.co/spaces/nanotron/ultrascale-playbook)（本篇结构的主要参考，有大量实测图）
- NVIDIA, [nccl-tests PERFORMANCE.md](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)（algbw/busbw 的定义）
- Rajbhandari et al., [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
- Shoeybi et al., [Megatron-LM](https://arxiv.org/abs/1909.08053)；Narayanan et al., [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)
- Liu et al., [Ring Attention with Blockwise Transformers](https://arxiv.org/abs/2310.01889)；Jacobs et al., [DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509)
- DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)（§3 基础设施、DualPipe）
- DeepSeek-AI, [DeepSeek-V4](https://arxiv.org/abs/2606.19348)（§3 EP 融合 kernel、Muon 的混合 ZeRO、CP）
