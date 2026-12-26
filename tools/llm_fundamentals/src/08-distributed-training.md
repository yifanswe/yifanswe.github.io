---
title: 分布式训练：数据、张量、流水线、专家与序列并行
desc: 一张卡放不下也算不完：集合通信、ZeRO/FSDP、张量并行、流水线并行、上下文并行，以及 DeepSeek-V3/V4 实际怎么切
date: 2026/12/26
---

## 这一篇解决什么问题

一个 600B 级别的模型，模型状态就要上 TB 显存，单卡 80 GB 放不下；就算放得下，14.8T token 的训练量一张卡要跑几百年。这一篇讲清楚把训练拆到几千张 GPU 上的五种切法——每种切的是什么、每步要通信多少字节、通信落在哪条链路上——以及前沿实验室把它们组合起来的实际布局。

读完能做什么：给定模型大小和集群（每节点几卡、NVLink/InfiniBand 带宽），算出每卡显存、选出数据并行（Data Parallelism，DP）、张量并行（Tensor Parallelism，TP）、流水线并行（Pipeline Parallelism，PP）、专家并行（Expert Parallelism，EP）、上下文并行（Context Parallelism，CP）的组合，并能看懂 Megatron、FSDP、DeepSeek 技术报告里的并行配置；能用 nccl-tests 的 busbw 判断通信是否跑满、用 NCCL 环境变量排查挂起；能按故障率算出检查点间隔，并说清分片异步检查点和弹性重启怎么配合。

**预计用时：** 全篇约 6 小时（阅读 3.5 + 动手 2.5）；两周核心路线只读其中一部分，见 [00 篇路线图](00-overview.md)。前置：[训练怎么跑起来的](03-training.md)（参数/梯度/优化器状态是什么）；如果“梯度”“反向传播”还陌生，先看 [机器学习最小基础](01a-ml-basics.md)。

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

$\Psi$ 是参数个数。这还不含激活（activation，前向时为反向保留的中间张量），激活随批大小和序列长度增长。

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
<svg viewBox="0 0 640 220" width="100%" xmlns="http://www.w3.org/2000/svg" font-size="12">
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
<text x="20" y="170">3 步后每个 rank 各持有一块的完整和（reduce-scatter 完成）；</text><text x="20" y="188">再传 3 步把完整块分发给所有人（all-gather）。</text>
<text x="20" y="206">每个 rank 总发送量 = 2(N−1) × S/N，与 N 几乎无关 → 带宽最优。</text>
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
| RoCE（以太网上的 RDMA，Llama 3 405B 用） | 每卡 400 Gb/s = 50 GB/s | Llama 3 报告 §3.3.1 |
| H100 PCIe Gen5（经 CPU/PCIe 交换） | 128 GB/s | NVIDIA H100 页面 |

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

### NCCL 层：算法、拓扑与排障

**ring 与 tree**。上面的 ring 公式只算了带宽项。加上每一步的固定启动延迟 $\alpha$（发起一次点对点传输、跨交换机的往返等，数量级是微秒），常用的 α-β 模型是：

$$t_\text{ring} \approx 2(N-1)\,\alpha + \frac{2(N-1)}{N}\cdot\frac{S}{B}, \qquad t_\text{tree} \approx 2\log_2 N\,\alpha + \frac{2S}{B}$$

- ring 要走 $2(N-1)$ 步，延迟项随 $N$ 线性增长；带宽项接近最优。
- NCCL 2.4 起加入双二叉树（double binary tree）：all-reduce 拆成 reduce + broadcast 沿树走，深度 $\log_2 N$；两棵互补的树各处理一半数据，每个节点收发的数据量和 ring 一样（[NVIDIA 博客](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)），在 24,576 张 GPU 上延迟比 ring 最多低 180 倍。
- 结论：大消息、少 rank 时 ring 和 tree 差不多；小消息或上千 rank 时 tree 远好于 ring。NCCL 按消息大小和拓扑自动选，`NCCL_ALGO` 可以强制（只用于排查）。

用 [08_ckpt_nccl.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/08_ckpt_nccl.py) 代入 $B = 50$ GB/s、$\alpha = 5\ \mu s$（$\alpha$ 是假设值）的真实输出：

```
     N        S   ring ms   tree ms  ring busbw GB/s
     8      1MB     0.105     0.070             16.7
     8   1000MB    35.070    40.030             49.9
    64      1MB     0.669     0.100              2.9
    64   1000MB    40.005    40.060             49.2
  1024      1MB    10.270     0.140              0.2
  1024   1000MB    50.191    40.100             39.8
 16384      1MB   163.870     0.180              0.0
 16384   1000MB   203.828    40.140              9.8
```

1 GB 梯度在 8 卡上 ring 略快（ring 带宽项是 $\frac{2(N-1)}{N} = 1.75$ 倍 $S/B$，tree 是 2 倍）；16,384 卡时 ring 的延迟项 $2 \times 16383 \times 5\ \mu s = 164$ ms 已经比带宽项还大。实际大集群还会用分层算法（节点内 NVLink 先归约，节点间再跑 ring/tree），NCCL 自动处理。

**busbw 的定义**（[nccl-tests PERFORMANCE.md](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)）：nccl-tests 输出 algbw $= S/t$ 和 busbw。busbw 把算法本身必须的传输量折算进去，使它能直接和硬件链路带宽比较、与 rank 数无关：all-reduce 乘 $\frac{2(N-1)}{N}$；reduce-scatter、all-gather、all-to-all 乘 $\frac{N-1}{N}$；broadcast、reduce 乘 1。例：8 卡 all-reduce 测得 algbw 200 GB/s，busbw $= 200 \times 14/8 = 350$ GB/s，再和 NVLink 单向 450 GB/s 比，利用率约 78%。

**节点内与节点间**：

- 节点内：H100 SXM 每卡 NVLink 900 GB/s（双向合计，单向 450 GB/s），8 卡经 NVSwitch 全互联，任意两卡之间都能跑满。PCIe 版 H100 只有 NVLink 桥（600 GB/s）或 PCIe Gen5 128 GB/s。
- 节点间：每卡一张 400 Gb/s（50 GB/s）的 InfiniBand NDR 或 RoCE 网卡。Llama 3 报告 §3.3.1 写到 405B 用的是 RoCE，较小的模型用 InfiniBand，两者都是每 GPU 400 Gbps；节点内外带宽差约 9 倍（450/50）。
- **轨道优化（rail-optimized）拓扑**：每个节点的第 $k$ 张网卡都接到第 $k$ 个交换机（"第 $k$ 条轨道"）。不同节点上编号相同的 GPU 之间只过一级交换机。NCCL 默认让同一个 ring/tree 始终用同编号的网卡，避免跨轨道；`NCCL_CROSS_NIC` 控制是否允许跨（[NCCL 环境变量文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)）。DeepSeek-V3 的 EP 路由“先走 IB 到目标节点上同编号的卡，再走 NVLink 转发”，就是在利用这种拓扑。

**排障常用环境变量**（名字都在 NCCL 和 PyTorch 官方文档里核对过）：

| 变量 | 用途 |
|---|---|
| `NCCL_DEBUG=INFO`（或 `WARN`）、`NCCL_DEBUG_SUBSYS=INIT,NET`、`NCCL_DEBUG_FILE` | 打印初始化、选了哪张网卡、ring/tree 拓扑；第一步永远是开它 |
| `NCCL_SOCKET_IFNAME`、`NCCL_IB_HCA` | 指定建连用的以太网口和用于数据的 IB 网卡；多网卡机器上选错会很慢或挂住 |
| `NCCL_IB_DISABLE=1`、`NCCL_P2P_DISABLE=1` | 关掉 IB / GPU 直连，用来二分定位是网络还是 NVLink 的问题 |
| `NCCL_NET_GDR_LEVEL`、`NCCL_IB_GID_INDEX` | GPUDirect RDMA 的使用距离；RoCE 下的 GID 索引 |
| `NCCL_TOPO_DUMP_FILE` | 把 NCCL 探测到的拓扑写成 XML，核对 GPU-网卡亲和 |
| `NCCL_ALGO`、`NCCL_PROTO` | 强制算法/协议；官方不建议在生产设置，只用于排查 |
| `TORCH_NCCL_TRACE_BUFFER_SIZE=2000`、`TORCH_NCCL_DUMP_ON_TIMEOUT=true`、`TORCH_FR_DUMP_TEMP_FILE=<路径前缀>` | PyTorch 的 NCCL Flight Recorder：在环形缓冲里记录最近的集合通信，超时时每个 rank 转储一份文件，再用 `torchfrtrace` 分析"哪个 rank 没进这个 all-reduce"（[Flight Recorder 教程](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html)，用法见 [第 17 篇](17-profiling-debugging-eval.md)） |
| `TORCH_NCCL_ASYNC_ERROR_HANDLING` | 不属于 Flight Recorder，是 watchdog 发现 NCCL 错误或超时后的处理方式：0 不处理，1 中止通信器并结束进程，2 只中止通信器，3 只结束进程（当前默认 3，见 [PyTorch 文档](https://docs.pytorch.org/docs/stable/torch_nccl_environment_variables.html)） |

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>在 8×H100 节点上把 08_parallel_sim.py 的后端换成 <code>nccl</code>、张量放到 <code>cuda</code>；编译 <a href="https://github.com/NVIDIA/nccl-tests">nccl-tests</a>，运行 <code>./build/all_reduce_perf -b 8 -e 4G -f 2 -g 8</code>（单进程 8 卡，消息从 8 B 翻倍到 4 GB），以及 <code>all_to_all_perf</code>、<code>reduce_scatter_perf</code>；两节点时用 <code>mpirun -np 16 ... ./build/all_reduce_perf -b 8 -e 4G -f 2 -g 1</code>。记录：(1) 小消息的 time（看 α）和大消息的 busbw（看 B），与本节 α-β 模型对照；(2) <code>NCCL_ALGO=Ring</code> 与 <code>Tree</code> 的交叉点；(3) 开 <code>NCCL_DEBUG=INFO</code> 看选了哪些网卡和通道。</div>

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
| DP | 不切 | $2\Psi + 2\Psi + 12\Psi$ | all-reduce 梯度（bf16，$2\Psi$ 字节） |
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

- $X$: [T, D]（T 个 token，模型宽度 D）
- $W_1$: [D, ff]，$W_2$: [ff, D]，ff 通常是 D 的 3–4 倍
- TP 度数记为 $N$（与第 2 节的 rank 数同一个符号）

**$W_1$ 按列切**：rank $r$ 拿 $W_1^{(r)}$: [D, ff/N]，算 $H^{(r)} = \text{GELU}(X W_1^{(r)})$: [T, ff/N]。GELU 是逐元素的，所以每卡只对自己那几列做激活，**不需要通信**。

**$W_2$ 按行切**：rank $r$ 拿 $W_2^{(r)}$: [ff/N, D]，算 $Y^{(r)} = H^{(r)} W_2^{(r)}$: [T, D]。矩阵乘按内维拆开就是求和：$Y = \sum_r Y^{(r)}$，所以最后**一次 all-reduce** 得到完整输出。

<figure>
<svg viewBox="0 0 640 200" width="100%" xmlns="http://www.w3.org/2000/svg" font-size="11">
<rect x="10" y="70" width="60" height="50" fill="#eceff1" stroke="#555"/><text x="40" y="99" text-anchor="middle">X [T,D]</text>
<text x="40" y="140" text-anchor="middle">各卡相同</text>
<g><rect x="110" y="40" width="30" height="110" fill="#bbdefb" stroke="#555"/><rect x="140" y="40" width="30" height="110" fill="#f8bbd0" stroke="#555"/><rect x="170" y="40" width="30" height="110" fill="#c8e6c9" stroke="#555"/><rect x="200" y="40" width="30" height="110" fill="#ffe0b2" stroke="#555"/>
<text x="170" y="30" text-anchor="middle">W1 按列切：每卡 [D, ff/4]</text></g>
<text x="285" y="99" text-anchor="middle">GELU</text><text x="285" y="115" text-anchor="middle">（本地）</text>
<g><rect x="330" y="40" width="110" height="27" fill="#bbdefb" stroke="#555"/><rect x="330" y="67" width="110" height="27" fill="#f8bbd0" stroke="#555"/><rect x="330" y="94" width="110" height="27" fill="#c8e6c9" stroke="#555"/><rect x="330" y="121" width="110" height="27" fill="#ffe0b2" stroke="#555"/>
<text x="385" y="30" text-anchor="middle">W2 按行切：每卡 [ff/4, D]</text></g>
<text x="500" y="90" text-anchor="middle">4 份部分和 [T,D]</text>
<text x="500" y="110" text-anchor="middle" fill="#c62828">all-reduce（唯一一次）</text>
<rect x="560" y="70" width="60" height="50" fill="#eceff1" stroke="#555"/><text x="590" y="99" text-anchor="middle">Y [T,D]</text>
<text x="320" y="185" text-anchor="middle">注意力同理：Q/K/V 投影按头切（列切），每卡算自己那几个头，输出投影 W_O 行切，最后一次 all-reduce</text>
</svg>
<figcaption>图 2：Megatron 张量并行的 MLP。前向每个子层 1 次 all-reduce，反向再 1 次。</figcaption>
</figure>

如果顺序反过来（$W_1$ 按行切），每卡算出的是 $XW_1$ 的部分和，必须先求和才能过 GELU（非线性函数不能拆到求和里），多一次通信。脚本把两种都跑了：

```
[张量并行] W1 列切 (64, 64), W2 行切 (64, 64); all-reduce 后与完整 MLP 最大误差 = 1.43e-06
  反例：W1 行切后直接过 GELU 再求和，误差 = 1.02e+00（错误）
```

**注意力**：Q/K/V 投影按头切，每卡只算 $H/N$ 个头的注意力（头之间互不依赖），输出投影 $W_O$ 行切，再一次 all-reduce。所以 TP 度数不能超过头数；用 GQA 时还受 KV 头数限制。

**通信量**：每个 transformer 层前向 2 次 all-reduce（注意力后、MLP 后），反向 2 次，每次 $T \times D$ 个激活。它在**关键路径上**——下一层要等它完成——很难和计算重叠，所以 TP 几乎总是限制在一个 NVLink 域（8 卡）内。

**序列并行（Sequence Parallelism，SP）**：TP 之外的 LayerNorm、dropout 仍在每卡上存完整 [T, D] 激活。Megatron 的 SP 把这些部分沿序列维切开，把 all-reduce 拆成 reduce-scatter + all-gather（总量不变），省下这部分激活显存。它容易和下一节的上下文并行混淆：Megatron SP 只能和 TP 一起用。

## 6. 上下文并行（CP）：序列太长时切序列

1M token 的序列，光一层的激活就放不下一张卡。CP 把长度为 $T$ 的序列切成 $N$ 段（$N$ 为 CP 的卡数），每卡 $T/N$ 个 token。MLP、LayerNorm 对每个 token 独立，天然可切；麻烦在注意力——每个 query 要看到所有之前的 key/value。两种主流做法：

**Ring Attention**（[Liu et al. 2023](https://arxiv.org/abs/2310.01889)）：每卡保留自己的 Q 段，把 K/V 段沿环传 $N-1$ 圈；每收到一段就用 [FlashAttention](06-flashattention.md) 的在线 softmax 累加，同时异步传下一段，通信藏在计算后面。因果掩码下前段 token 要算的少、后段多，直接按顺序切会负载不均；常用 zig-zag 切法（每卡拿一前一后两段）平衡。

**DeepSpeed-Ulysses**（[Jacobs et al. 2023](https://arxiv.org/abs/2309.14509)）：进注意力前做一次 all-to-all，把“每卡 $T/N$ 个 token、全部 $H$ 个头”转成“每卡全部 $T$ 个 token、$H/N$ 个头”；算完注意力再 all-to-all 换回来。论文的分析：每个 transformer 层的每链路通信量是 $4TD/N$（论文原文写作 $4Nh/P$，其中 $N$ 是序列长度、$h$ 是隐藏维、$P$ 是卡数；本文统一记为 $T$、$D$、$N$），序列长度 $T$ 和卡数 $N$ 等比增加时通信量不变。限制：并行度不能超过头数（用 GQA 时还受 $H_{kv}$ 限制）。

生产里两者常组合（节点内 Ulysses、节点间 Ring）。DeepSeek-V4 的压缩注意力（CSA/HCA，见 [第 11 篇](11-kv-compression.md)）需要连续 $m$ 个 KV 才能压成一条，跨 CP 边界会被切断。据 V4 报告 §3.4.3，他们用两阶段通信：先把每个 rank 最后 $m$ 个未压缩 KV 发给下一个 rank，再 all-gather 各 rank 压缩后的 KV。

## 7. 流水线并行（PP）：按层切

把 $L$ 层分成 $p$ 段（stage），每卡放一段，激活在相邻卡之间点对点传递。每次传的只是边界上的一个 [micro_batch, seq, d] 张量，通信量小，适合跨节点。

问题是**气泡**（bubble）：第 1 段算完第一个 micro-batch 交给第 2 段之前，后面的卡都在等。把 batch 切成 $m$ 个微批次（micro-batch），让流水线填满，空闲时间占比为

$$\text{bubble} = \frac{p-1}{m+p-1}$$

- $p$：流水线段数；$m$：每步的 micro-batch 数。
- 推导（以 GPipe 为例，前向一份耗时 $t_f$、反向一份耗时 $t_b$）：前向阶段，第 1 段连续做 $m$ 个前向；第 $p$ 段要等前面 $p-1$ 段各传一次才拿到第一个微批，所以全部前向结束要 $(m+p-1)t_f$。反向从第 $p$ 段往回传，同理第 1 段要等后面 $p-1$ 段各做完一次反向才拿到第一个梯度，全部反向结束要 $(m+p-1)t_b$。一步总长 $(m+p-1)(t_f+t_b)$，而每段真正在算的只有 $m(t_f+t_b)$，空闲 $(p-1)(t_f+t_b)$，占比即上式。也就是说：第 1 段做完自己的 $m$ 个前向后，要空等反向从第 $p$ 段一路传回来。1F1B 只改变执行顺序，不改变这个空闲总量。
- 例：$p=8, m=32$ 时气泡 17.9%；$m=8$ 时 46.7%。
- 注意口径：Megatron 论文（Narayanan et al. 2021 §2.2）把气泡写成相对“理想计算时间”的比例 $\frac{p-1}{m}$，分母不含气泡本身；本文和动画用的是占**总时长**的比例。两者在 $m \gg p$ 时接近。

两种基础调度：

- **GPipe**：所有 micro-batch 先全部前向，再全部反向。每段要同时保留 $m$ 份激活。
- **1F1B**（one forward one backward）：预热几个前向后，前向和反向交替。气泡大小和 GPipe 一样，但每段最多同时保留 $p$ 份激活，显存与 $m$ 无关，所以可以把 $m$ 加大来压气泡。

<div class="viz" id="viz-08-bubble"></div>

试一试：调到 $p=4$、$m=4$，先用公式预测气泡占比（$3/7 \approx 42.9\%$），再看动画读数核对；然后在 GPipe 和 1F1B 之间切换，预测气泡不变、但 1F1B 每段同时存的激活份数从 $m$ 降到最多 $p$。

**交错（interleaved）1F1B**：每卡放 $v$ 段不连续的层（例如卡 0 放第 1、5 层，卡 1 放 2、6 层），每段更短，气泡时间缩小为原来的 $1/v$（论文给出的比例为 $\frac{1}{v}\cdot\frac{p-1}{m}$），代价是点对点通信多 $v$ 倍（Megatron-LM 的实现，见 [Narayanan et al. 2021](https://arxiv.org/abs/2104.04473)）。

**DualPipe（DeepSeek-V3）**：V3 的跨节点 EP 让计算与通信之比接近 1:1。据 V3 报告 §3.2.1，DualPipe 的要点是：

1. 把一对前向块和反向块各拆成注意力、all-to-all 分发、MLP、all-to-all 合并四部分，反向再拆成“对输入求导”和“对权重求导”（来自 ZeroBubble），重新排布，让一个块的计算覆盖另一个块的通信，并手调 GPU 的流式多处理器（Streaming Multiprocessor，SM，GPU 上独立调度的计算单元）分给通信与计算的比例；
2. 从流水线两端同时喂 micro-batch（双向）。

报告 Table 2 的对比：1F1B 气泡 $(PP-1)(F+B)$；DualPipe 为 $(\frac{PP}{2}-1)(F\&B + B - 3W)$，代价是每卡存两份参数、激活峰值 $PP+1$ 份。因为 V3 的 EP 很大，每卡上的参数不多，多一份副本可以接受。

## 8. 专家并行（EP） {#8-ep}

混合专家（Mixture of Experts，MoE）模型（[第 09 篇](09-mixture-of-experts.md) 详讲）每层有几百个专家，每个 token 只用其中几个。EP 把不同专家放到不同卡上，用 all-to-all 把 token 送到它选中专家所在的卡（dispatch），算完再送回（combine）。和 TP 不同，EP 不切矩阵，只搬 token。非 MoE 部分（注意力）没被 EP 切，所以 EP 一般和 DP 共用同一批卡：同一组卡在注意力里是 DP，在 MoE 层里是 EP。

**EP 的通信库：DeepEP**。用 NCCL 的通用 all-to-all 做 MoE 分发有两个问题：每个 token 发往的卡数和数据量每步都不同（不规则），而且通用 all-to-all 不知道节点内走 NVLink、节点间走 RDMA 的两级拓扑。DeepSeek 开源的 [DeepEP](https://github.com/deepseek-ai/DeepEP) 专门实现 MoE 的 dispatch/combine kernel：高吞吐模式用于训练和推理 prefill（按 DeepSeek-V3 报告的做法，跨节点先走 RDMA 到目标节点上同编号的卡，再走 NVLink 转发）；低延迟模式用于推理解码（vLLM 文档注明支持 CUDA graph）；支持 FP8 分发。这些 kernel 自己占用一部分 SM 做通信，所以要和计算 SM 数一起调（V3 报告：20 个 SM 即可跑满 IB 和 NVLink）。vLLM 推理用 `--all2all-backend deepep_high_throughput / deepep_low_latency` 选择它（见 [第 07 篇](07-serving-systems.md)）。路由、负载均衡和通信量的推导见 [第 09 篇](09-mixture-of-experts.md)。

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

试一试：选 TP=8、PP=2、DP=4、ZeRO-1，先按 $\frac{4\Psi}{TP\cdot PP} + \frac{12\Psi}{TP\cdot PP\cdot DP}$ 预测每卡模型状态（70B 时 17.5 + 13.1 ≈ 31 GB），再看图里的读数核对；然后改成 TP=8、PP=1、DP=8，预测每卡变成 35 + 13.1 ≈ 48 GB，再看图核对。

## 11. 检查点与容错

几千张卡同步训练，任何一张卡、一根线、一个交换机出错，整个作业都要停。这一节回答四个问题：多久坏一次、检查点多大、多久存一次、坏了怎么快速恢复。

**多久坏一次**。Llama 3 报告 §3.3.4（405B，最多 16K 张 H100）：54 天里作业中断 466 次，其中 47 次是计划内维护，**419 次是意外中断**，约 78% 确认或怀疑是硬件问题；GPU 相关问题占意外中断的 58.7%，表 5 里最大的几项是 GPU 故障 148 次、HBM3 显存 72 次、软件 bug 54 次、网络交换机/线缆 35 次；静默数据损坏（silent data corruption，SDC）6 次。即使这样他们的有效训练时间仍超过 90%，期间只有 3 次需要大量人工介入。419 次 / 54 天 → 平均每 **3.09 小时**意外中断一次。中断率大致和硬件数量成正比：同样的硬件可靠性，4,096 卡时约 12.4 小时一次，65,536 卡时约 46 分钟一次（08_ckpt_nccl.py 的输出，按线性外推，是估算）。

**检查点多大、写多久**。检查点要存能完整恢复训练的状态：fp32 主参数 + Adam 的 m、v（12 字节/参数），通常再加 bf16 参数（2 字节）；梯度不用存。405B 约 5.67 TB，671B 约 9.39 TB。Llama 3 的存储（Tectonic）持续吞吐 2 TB/s、峰值 7 TB/s，报告说每卡要存的状态从 1 MB 到 4 GB 不等，难点是检查点写入的突发流量会在短时间内打满存储。按 2 TB/s 算，405B 一次同步写约 2.8 s；但前提是几千个 rank 同时并行写各自的分片，单进程 `torch.save` 写 5 TB 是不可能的。

**分片 + 异步：PyTorch Distributed Checkpoint（DCP）**。[`torch.distributed.checkpoint`](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html) 的设计：

- 每个 rank 只写自己持有的分片（FSDP 的 `DTensor`/`ShardedTensor`），一个检查点是一个目录，至少每个 rank 一个文件，外加一份全局元数据，记录"每个张量的哪一块在哪个文件"；
- **加载时重切分**（load-time resharding）：用 64 卡 FSDP 存的检查点，可以直接加载到 48 卡 FSDP 或 TP4×DP12 的布局上，每个 rank 按元数据只读自己新布局需要的那部分。这是"坏了几台机器后缩小规模继续训"的前提；
- `async_save`：先把状态拷到 CPU 内存（staging），然后在后台线程写存储，训练立即继续。GPU 只为"显存 → 主机内存"这次拷贝停顿；文档标注这个接口仍是实验性的。

```python
import torch.distributed.checkpoint as dcp
state = {"model": model.state_dict(), "optim": optim.state_dict(), "step": step}
fut = dcp.async_save(state, checkpoint_id=f"/ckpt/step{step}")   # 拷到 CPU 后立即返回
...                                                              # 训练继续
fut.result()                                                     # 下次保存前确认上次写完
dcp.load(state, checkpoint_id="/ckpt/step1000")                  # 新布局下原地加载、自动重切分
```

**多久存一次：Young/Daly 公式**。存得太勤，写检查点的停顿 $\delta$ 累积起来浪费时间；存得太少，每次故障要重算的工作多。设平均故障间隔（mean time to interrupt，MTTI）为 $M$，Young（1974）给出的最优计算间隔是 $t_\text{ckpt} \approx \sqrt{2\delta M}$；Daly（[2006](https://doi.org/10.1016/j.future.2004.11.016)，式 38）的最低阶修正是

$$t_\text{ckpt,opt} \approx \begin{cases}\sqrt{2\delta M} - \delta & \delta < M/2 \\ M & \delta \ge M/2\end{cases}$$

- $\delta$：每次保存让训练停顿的时间（异步保存时只算拷到 CPU 的部分）；$M$：平均多久中断一次；$t_\text{ckpt}$：两次保存之间的纯计算时间（不用 $\tau$，$\tau$ 在本系列专指采样温度）。
- 适用范围：Daly 推导一阶模型时假设 $t_\text{ckpt} + \delta \ll M$（式 12）。他的高阶版本（式 37）在 $\sqrt{2\delta M}$ 上再乘 $1 + \frac13\sqrt{\delta/2M} + \frac19\cdot\frac{\delta}{2M}$，适用于 $\delta < 2M$，$\delta \ge 2M$ 时取 $M$；论文称上面这个最低阶版本即使在最坏的 $\delta = M/2$ 处，总耗时相对误差也小于 5%。
- 直觉：浪费 ≈ $\frac{\delta}{t_\text{ckpt}}$（保存开销）$+ \frac{t_\text{ckpt}}{2M}$（每次故障平均丢半个间隔）$+ \frac{R}{M}$（重启耗时 $R$），对 $t_\text{ckpt}$ 求最小即得 $\sqrt{2\delta M}$。Daly 的完整模型表明重启时间 $R$ 不影响最优间隔，但直接扣效率。

[08_ckpt_nccl.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/08_ckpt_nccl.py) 用 Llama 3 的 $M = 3.09$ h、假设 $R = 10$ 分钟，同时用蒙特卡洛（指数分布的故障）验证，真实输出（`t_ckpt*` 为公式给出的最优间隔）：

```
[最优间隔] M = 3.09 h, 重启 R = 10 min（假设）
    δ(阻塞写)   t_ckpt*      模型有效率      模拟有效率
       5 s     5.5 m      91.6%      92.1%
      30 s    13.1 m      87.3%      88.1%
     120 s    25.2 m      79.9%      81.6%
     600 s    50.9 m      61.8%      67.0%
  δ=120 s 时扫一遍 t_ckpt（模拟）：
    t_ckpt =   5 min -> 有效率 66.5%
    t_ckpt =  10 min -> 有效率 76.5%
    t_ckpt =  20 min -> 有效率 81.2%
    t_ckpt =  40 min -> 有效率 80.5%
    t_ckpt =  80 min -> 有效率 73.6%
    t_ckpt = 160 min -> 有效率 58.7%
```

读法：阻塞时间从 600 s 降到 5 s（同步写 → 异步保存），有效率从约 62–67% 升到约 92%；在最优点附近曲线很平（20–40 分钟差不到 1 个百分点），但偏离 2 倍左右就损失 5–8 个百分点（10 分钟 76.5%、80 分钟 73.6%，对比最优约 81%）。600 s 一行模型比模拟低 5 个百分点，原因不是 $\delta$ 接近 $M$（600 s 只占 $M$ 的 5%），而是这时 $t_\text{ckpt} \approx 51$ 分钟已是 $M$（185 分钟）的 27%，“$t_\text{ckpt} + \delta \ll M$”不再成立：一个间隔内的故障更偏向间隔前段，“平均丢半个间隔”高估了重算量。这也是 Llama 3 团队"缩短作业启动和检查点时间"的原因：$R$ 和 $\delta$ 每降一点，有效训练时间就直接涨。

**坏了怎么恢复**：

- **弹性重启**：`torchrun --nnodes=MIN:MAX --max-restarts=N` 的弹性模式（[TorchElastic 文档](https://docs.pytorch.org/docs/stable/elastic/run.html)）在有 worker 失败时重新组建进程组并重启所有 worker，节点数可以在 MIN 和 MAX 之间变化。配合 DCP 的重切分，DP 规模可以从 64 降到 56 继续。
- **热备节点**（hot spare）：调度器预留少量空闲节点，坏节点被摘除后立即补上，布局不变，不需要重切分，只要从最近的检查点重启。
- **straggler（慢卡）**：同步训练里一张慢卡拖慢所有卡，而且不报错。Llama 3 报告：慢卡通常表现为"能工作但很慢的通信"，他们用工具对选定进程组的通信按可疑程度排序，只查前几个嫌疑就能找到。实际做法是每步记录每个 rank 的计算时间和集合通信等待时间，找出持续偏离中位数的 rank。
- **挂起与超时**：NCCL 集合通信里某个 rank 没到场时其他 rank 会一直等。PyTorch 的 NCCL watchdog 超时后中止通信器；开 flight recorder（上文 `TORCH_NCCL_TRACE_BUFFER_SIZE`、`TORCH_NCCL_DUMP_ON_TIMEOUT`、`TORCH_FR_DUMP_TEMP_FILE`）可以转储每个 rank 最后在等哪个集合通信。Llama 3 报告说他们大量使用这个功能定位挂起和性能问题。
- **静默数据损坏（SDC）**：硬件算错但不报错，表现为损失尖峰、NaN 或不同副本参数不一致。常见检测手段：监控损失和梯度范数的突变；定期比较 DP 副本之间参数的校验和（同步训练里它们应完全相同）；对可疑节点重放同一批数据比较结果。DeepSeek-V4 报告 §4.2.3 描述了检测到损失尖峰后自动短暂回滚、并临时启用 Anticipatory Routing 的机制（单纯回滚不能阻止尖峰复发）。

**激活检查点**（activation checkpointing，也叫重算）与上面的检查点无关，指反向时重算部分前向以省激活显存，见 [第 03 篇](03-training.md)。

## 12. MFU：衡量并行配置的统一指标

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

- 它的通信量公式是什么？随序列长度、卡数、专家数怎么变？（例：Ulysses 每链路通信量 $O(T/N)$，$T$ 与卡数 $N$ 同比增长时不变；Megatron SP 是 $O(T)$，与卡数无关，只随序列变长线性增长。）
- 通信落在哪条链路上（NVLink 还是 IB）？论文的测试集群带宽和你的一样吗？很多方法在 NVLink 全互联上好看，到 IB 上就不成立。
- 它省掉的气泡或通信，是不是被更多显存（DualPipe 两份参数）或更复杂的调度换来的？
- 和模型结构耦合吗？DualPipe 是为 1:1 的 EP 通信比设计的；V4 的 CP 是为压缩注意力设计的。换一个模型可能没意义。
- 离生产多远：有没有在千卡以上跑过完整预训练？有没有进 Megatron-Core / TorchTitan / DeepSpeed？

## 动手练习

**练习 1：验证 ring all-reduce 的发送量。** 运行 `08_parallel_sim.py`，把 `WORLD` 改成 2 和 3，确认手写 ring all-reduce 每个 rank 的发送量总是 $\frac{2(N-1)}{N} n$，且结果与内置 all-reduce 一致。**预期：** $N=2$ 时每个 rank 发送 1,048,576 个元素、误差 0.00e+00；$N=3$ 时发送 1,398,100 个、误差约 1.91e-06。

<details markdown="1"><summary>参考解答</summary>

脚本把张量长度取成 $N$ 的整数倍（$n = \lfloor 2^{20}/N \rfloor \cdot N$），所以直接改 `WORLD` 即可。本机实测：$N=2$ 时 $n = 1{,}048{,}576$，发送 1,048,576 个元素（$= n$），误差 0.00e+00；$N=3$ 时 $n = 1{,}048{,}575$，发送 1,398,100 个（$= \frac{4}{3}n$），误差 1.91e-06。发送量必须与理论值完全相等；误差只要在 1e-5 以内即可，来自浮点加法顺序。

延伸：用 `zero_memory()` 算 DeepSeek-V3（671B）在 2048 卡纯 ZeRO-3 下的每卡模型状态：$16 \times 671\times10^9 / 2048 = 5.24$ GB。显存够，但 ZeRO-3 每层前向、反向都要在 2048 卡上 all-gather 参数，大部分流量走 50 GB/s 的 IB，rank 数大、延迟项大；EP 只搬 token，PP 只传边界激活，所以他们选 PP+EP+ZeRO-1。

</details>

**练习 2：流水线气泡。** 气泡动画里 $p$ 最大 8、$m$ 最大 32。固定 $p=8$：读出 $m=32$ 时的气泡占比；再用公式求气泡低于 10% 所需的最小 $m$。**预期：** $m=32$ 时约 17.9%；最小 $m = 64$。

<details markdown="1"><summary>参考解答</summary>

$m=32$：$7/39 = 17.9\%$（动画读数应在 ±1 个百分点内）。$(p-1)/(m+p-1) < 0.1 \Rightarrow m > 63$，最小 $m = 64$。

</details>

**练习 3：检查点间隔。** 一个 4,096 卡的作业，用 Llama 3 的故障率按卡数线性外推得 $M = 12.37$ h；异步保存的阻塞时间 $\delta = 30$ s。用 Daly 公式算最优间隔 $t_\text{ckpt}$；如果团队按习惯每 2 小时存一次，浪费的主要来源是哪一项？**预期：** $t_\text{ckpt} \approx 26.7$ 分钟；每 2 小时存一次时重算浪费约 8.1%，按最优间隔两项合计约 3.7%。

<details markdown="1"><summary>参考解答</summary>

$t_\text{ckpt} = \sqrt{2 \times 30 \times 44{,}540} - 30 \approx 1{,}605\ \text{s} = 26.7$ 分钟（容差 ±0.5 分钟；$\delta/M = 0.07\%$，$t_\text{ckpt}/M = 3.6\%$，一阶模型适用）。每 2 小时存一次时，保存开销 $\delta/t_\text{ckpt} = 30/7200 = 0.4\%$ 可以忽略，主要浪费是故障后平均重算半个间隔：$t_\text{ckpt}/(2M) = 1/12.37 \approx 8.1\%$；按最优间隔则两项合计约 $1.9\% + 1.8\% = 3.7\%$。

</details>

**练习 4：busbw 与 MFU。** 8 卡 all-reduce 的 nccl-tests 在 1 GB 消息上报告 algbw = 200 GB/s，busbw 应该是多少？换成 all-gather、algbw 同样 200 GB/s 呢？各自该和什么硬件数字比？**预期：** all-reduce busbw 350 GB/s（约为 NVLink 单向 450 GB/s 的 78%），all-gather 175 GB/s（约 39%）。

<details markdown="1"><summary>参考解答</summary>

all-reduce：$200 \times 2 \times 7/8 = 350$ GB/s；all-gather：$200 \times 7/8 = 175$ GB/s。都和每卡单向链路带宽比（节点内 NVLink 单向 450 GB/s），所以这次 all-reduce 跑到约 78%，all-gather 只有约 39%，后者值得查。

延伸（MFU 合理性检查）：H100 SXM 稠密 BF16 峰值按 989 TFLOP/s 计（[NVIDIA 数据表](https://www.nvidia.com/en-us/data-center/h100/) 的 1979 带星号，是含 2:4 稀疏的数）。70B 模型在 64 卡上若测得每秒 140k token：$140000 \times 6 \times 70\times10^9 / (64 \times 989\times10^{12}) = 92.9\%$——不可能，说明测量或公式有误（例如把 token 数算重了）。现实中 40%–55% 更常见，对应约 6.03 万–8.29 万 token/s。

</details>

## 自检：你现在应该能

- 写出 ring all-reduce 的 α-β 时间公式，说出 busbw 与 algbw 的换算系数，并解释为什么上千卡的小消息要用 tree。
- 对 70B 稠密模型和一个 MoE 模型各给出一个 TP/PP/DP/EP 布局，并按 ZeRO 阶段算出每卡模型状态。
- 用 $T$（序列长度）和 $N$（卡数）写出 Ulysses 每链路通信量，并说明为什么 TP、Ulysses 的度数受头数限制。
- 从零推导 $\frac{p-1}{m+p-1}$ 的气泡公式。
- 给定 MTTI 和保存阻塞时间，用 Young/Daly 公式算检查点间隔，并说出 DCP 的分片保存、异步保存、加载时重切分各解决什么问题。

## 延伸阅读

- Hugging Face, [The Ultra-Scale Playbook: Training LLMs on GPU Clusters](https://huggingface.co/spaces/nanotron/ultrascale-playbook)（本篇结构的主要参考，有大量实测图）
- NVIDIA, [nccl-tests PERFORMANCE.md](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)（algbw/busbw 的定义）
- Rajbhandari et al., [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
- Shoeybi et al., [Megatron-LM](https://arxiv.org/abs/1909.08053)；Narayanan et al., [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)
- Liu et al., [Ring Attention with Blockwise Transformers](https://arxiv.org/abs/2310.01889)；Jacobs et al., [DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509)
- DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)（§3 基础设施、DualPipe）
- DeepSeek-AI, [DeepSeek-V4](https://arxiv.org/abs/2606.19348)（§3 EP 融合 kernel、Muon 的混合 ZeRO、CP）
- Llama Team, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)（§3.3 基础设施：存储、RoCE、§3.3.4 可靠性与故障统计）
- NVIDIA, [NCCL 环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)；[Massively Scale Your Deep Learning Training with NCCL 2.4](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)（双二叉树）；[nccl-tests](https://github.com/NVIDIA/nccl-tests)
- PyTorch, [Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)；[torchrun（弹性启动）](https://docs.pytorch.org/docs/stable/elastic/run.html)；[NCCL 相关环境变量](https://docs.pytorch.org/docs/stable/torch_nccl_environment_variables.html)
- J. T. Daly, [A higher order estimate of the optimum checkpoint interval for restart dumps](https://doi.org/10.1016/j.future.2004.11.016)（FGCS 2006）
- DeepSeek-AI, [DeepEP](https://github.com/deepseek-ai/DeepEP)
