---
title: FlashAttention：分块计算与在线 softmax
desc: 为什么朴素注意力要把 [seq, seq] 分数矩阵写进显存；在线 softmax 的逐步推导；FlashAttention 前向、靠重算的反向；FA2/FA3/FA4 各改了什么；解码时的 Flash-Decoding。附可运行的分块实现与内存实测。
date: 2026/12/26
---

## 这一篇解决什么问题

注意力（attention）的数学定义里有一个 `[seq, seq]` 的分数矩阵。朴素实现把它整块写进 GPU 显存（高带宽显存，High Bandwidth Memory，HBM）再读回来，序列一长，显存占用按 $N^2$ 涨，读写带宽也被它吃掉。FlashAttention 不改变计算结果（是精确注意力，不是近似），只改变计算顺序：把 Q、K、V 切成小块，在片上 SRAM（每个计算单元自带的共享内存和寄存器，容量约百 KB 级，带宽远高于 HBM）里算完一块就丢，靠"在线 softmax"把各块的结果正确地拼起来。2026 年所有主流训练框架和推理引擎（vLLM、SGLang、Megatron）跑的注意力 kernel 大多建立在这套分块 + 在线 softmax 的思路上（FlashAttention 本身或 FlashInfer 等同类实现）。

读完你能：

- 说清朴素注意力的显存和带宽瓶颈在哪，并用一个真实模型的配置算出分数矩阵有多大；
- 手推在线 softmax（运行最大值 $m$、运行和 $\ell$、累加器重缩放），并用一个 6 个数的例子逐步验证；
- 读懂 FlashAttention 的前向算法和"保存 logsumexp、反向时重算"的反向算法；
- 说出 FlashAttention-2/3/4 和 Flash-Decoding 分别针对什么硬件瓶颈改了什么；
- 自己跑一个纯 numpy 的分块实现，看它和朴素实现的误差、峰值内存差多少。

预计用时：阅读 4–5 小时，动手 6–8 小时（含练习）。按一个月的学习计划，安排 2 天。

前置：[GPU 性能模型](05-gpu-performance-model.md) 里的 HBM / SRAM、算术强度；[从零写一个 GPT](02-gpt-from-scratch.md) 里的注意力公式。没接触过机器学习的读者先读 [机器学习从零开始](01a-ml-basics.md)。本篇以注意力算法为主，末尾有一节简要说明 GPU 上怎么用 Triton / torch.compile 把它写成一个融合 kernel。

讲解顺序参考 Zihao Ye 的课程笔记 [From Online Softmax to FlashAttention](https://courses.cs.washington.edu/courses/cse599m/23sp/notes/flashattn.pdf)（UW CSE 599M）：先看三遍扫描的安全 softmax，再把它压成两遍（在线 softmax），最后发现我们要的其实是 $O$ 而不是 softmax 本身，于是可以压成一遍，这一遍就是 FlashAttention。

## 朴素注意力：一个 [N, N] 矩阵进出显存

先回忆单个注意力头要算什么：每个查询位置 $i$ 对所有键位置 $j$ 打分，分数做 softmax 变成权重，再对值向量加权求和。

$$
S = \frac{QK^\top}{\sqrt{d}},\qquad P = \mathrm{softmax}(S)\ (\text{按行}),\qquad O = PV
$$

- $Q, K, V$：形状 `[N, d]`，$N$ 是序列长度，$d$ 是每个头的维度（head_dim，常见 64–256）；
- $S$：分数矩阵 `[N, N]`，$S_{ij}$ 是第 $i$ 个查询和第 $j$ 个键的点积；
- $P$：对 $S$ 每一行做 softmax 后的权重 `[N, N]`，每行和为 1；
- $O$：输出 `[N, d]`。

softmax 对一行 $x = (x_1,\dots,x_N)$ 的定义是 $\mathrm{softmax}(x)_j = e^{x_j} / \sum_k e^{x_k}$。实际实现都先减去行最大值 $m=\max_k x_k$ 再取指数，结果不变，但避免 $e^{x}$ 溢出（FP16 最大约 65504，$x>11$ 时 $e^x$ 就溢出）。这叫安全 softmax（safe softmax），它要三遍扫描：一遍求最大值，一遍求 $\sum e^{x_k-m}$，一遍写出每个 $e^{x_j-m}/\sum$。

朴素实现（PyTorch 里一行一行写出来就是这样）是三个独立的 kernel：

1. `S = Q @ K.T`：从 HBM 读 Q、K，**把 `[N, N]` 的 S 写回 HBM**；
2. `P = softmax(S)`：**读 S，写 P**，又是两次 `[N, N]` 的 HBM 读写；
3. `O = P @ V`：**读 P** 和 V，写 O。

FlashAttention 论文（Dao et al., 2022）的定理 2 给了量级：朴素注意力的 HBM 访问量是 $\Theta(Nd + N^2)$，FlashAttention 是 $\Theta(N^2 d^2 / M)$，$M$ 是 SRAM 大小。$d$ 取 64–128、$M$ 约 100 KB 时，$d^2/M$ 远小于 1。论文在 A100 上测 GPT-2 medium（序列 1024，head_dim 64，16 头，batch 64）前向+反向：朴素注意力 HBM 读写 40.3 GB、41.7 ms；FlashAttention 4.4 GB、7.3 ms，而它的 FLOPs 反而更多（75.2 vs 66.6 GFLOPs，多出来的是反向重算）。瓶颈是读写，不是算力。

### 用 2026 年的模型算一下 S 有多大

以 Qwen4-35B-A3B 为例（配置取自部署分析论文 [arXiv 2612.17856](https://arxiv.org/abs/2612.17856)）：40 层里只有 10 层是有 KV 缓存的稀疏注意力（QSA）层，每层 16 个查询头、2 个 KV 头，head_dim = 256；其余 30 层是 Gated DeltaNet 线性注意力，没有 `[N, N]` 矩阵（见 [线性注意力](13-linear-attention-hybrid.md)）。假设在这样一层里对 32K token 的提示做稠密的注意力 prefill（实际的 QSA 每个查询只选最多 2,048 个 token，这里只是为了算出"如果做稠密注意力"的规模）：

$$
\text{S 的大小} = \underbrace{16}_{\text{头}} \times \underbrace{32768^2}_{N^2} \times 4\ \text{字节 (FP32)} \approx 68.7\ \text{GB}
$$

单层、单条序列就接近一张 H100（80 GB）的全部显存。而 Q、K、V 本身只有 $32768 \times (16+2+2) \times 256 \times 2$ 字节 ≈ 336 MB。分数矩阵比输入大两个数量级，而且它只是中间结果，算完就没用了。作为对照，经典的 Llama-3.1-8B（32 个查询头，head_dim 128）在 32K 下 S 是 $32\times 32768^2\times 4$ ≈ 137 GB/层。

FlashAttention 的目标就是：**不让 S 和 P 出现在 HBM 里**。

## 在线 softmax：从三遍扫描到一遍

难点在 softmax。矩阵乘法可以随便切块，因为加法满足结合律，每块的部分和加起来就是结果。softmax 不行：分母 $\sum_k e^{x_k - m}$ 里的 $m$ 是整行的最大值，没看完整行之前不知道它是多少。

### 第一步：边扫边维护最大值和指数和

把一行分成若干块逐块处理。维护两个标量：

- $m$：到目前为止见过的最大值（运行最大值，running max）；
- $\ell$：到目前为止的 $\sum e^{x_k - m}$，**以当前的 $m$ 为基准**（运行和，running sum）。

来了新的一块 $x^{(b)}$ 时：

$$
m_{\text{new}} = \max\big(m,\ \max_j x^{(b)}_j\big),\qquad
\ell_{\text{new}} = e^{\,m - m_{\text{new}}}\,\ell \;+\; \sum_j e^{\,x^{(b)}_j - m_{\text{new}}}
$$

第一项是关键：旧的 $\ell$ 是以旧最大值 $m$ 为基准算的，每一项都是 $e^{x_k - m}$；现在基准变成 $m_{\text{new}}$，每一项应该是

$$
e^{x_k - m_{\text{new}}} = e^{x_k - m}\cdot e^{m - m_{\text{new}}}
$$

所以整个旧和乘一个修正系数 $\alpha = e^{m - m_{\text{new}}}$ 就行，不用回头看旧数据。如果最大值没变，$\alpha = 1$。

### 一个 6 个数的例子

$x = [1, 3, 2, 5, 4, 0]$，每块 2 个数。下面是 [06_flash_attention.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/06_flash_attention.py) 第 1 节的真实输出，逐步解释：

| 处理的块 | 块内最大 | $m$ 变化 | $\alpha=e^{m_\text{old}-m_\text{new}}$ | $\ell$ 的计算 | $\ell$ |
|---|---|---|---|---|---|
| [1, 3] | 3 | −∞ → 3 | 0（没有旧状态） | $e^{1-3}+e^{0}$ | 1.135335 |
| [2, 5] | 5 | 3 → 5 | $e^{-2}=0.1353$ | $0.1353\times1.135335 + e^{-3}+e^{0}$ | 1.203438 |
| [4, 0] | 4 | 5 → 5 | 1 | $1.203438 + e^{-1}+e^{-5}$ | 1.578055 |

一次性算的 $\sum_k e^{x_k - 5} = 1.578055$，相同。softmax 结果是 `[0.0116, 0.0858, 0.0315, 0.6337, 0.2331, 0.0043]`。

这就是 Milakov & Gimelshein 2018 年的 [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)。它把三遍扫描压成两遍（第一遍同时得到 $m$ 和 $\ell$，第二遍写出概率）。但 softmax 的输出 $P$ 本身还是 `[N, N]`，仍然要写出去。

### 第二步：我们要的不是 P，是 O = PV

注意力最终只要 $O$ 的第 $i$ 行 $o_i = \sum_j P_{ij} v_j$（$v_j$ 是 V 的第 $j$ 行，形状 `[d]`）。对 $o_i$ 用同样的技巧：维护一个**未归一化**的累加器

$$
\mathrm{acc} = \sum_{k\ \text{已见}} e^{x_k - m}\, v_k \quad(\text{形状 } [d])
$$

它和 $\ell$ 一样以当前 $m$ 为基准，所以 $m$ 变大时一样乘 $\alpha$：

$$
\mathrm{acc}_{\text{new}} = \alpha\cdot \mathrm{acc} + \sum_j e^{\,x^{(b)}_j - m_{\text{new}}}\, v^{(b)}_j
$$

扫完整行后 $o_i = \mathrm{acc}/\ell$。一遍扫描，不需要任何 `[N]` 长度的中间结果，更不需要 `[N, N]`。每一块只需要：读入这一块的 K、V，算出这一块的分数，更新三个状态 $(m, \ell, \mathrm{acc})$，然后把分数丢掉。

下面的交互图是一个 Q 块里的一行扫过 4 个 K/V 块的全过程。每一步看 $m$ 是否变大、$\alpha$ 是多少、$\ell$ 和 $\mathrm{acc}$ 怎么变，最后 $\mathrm{acc}/\ell$ 等于一次性计算的结果。

<div class="viz" id="viz-06-flash-tiles"></div>
<script src="/llm-fundamentals/assets/06-flash-tiles.js"></script>

## FlashAttention 前向：把一行推广到一块

GPU 上不是一行一行算，而是一块一块算，因为矩阵乘法要喂给 Tensor Core 才快。把 Q 按行切成 $T_r$ 块，每块 `[B_r, d]`；把 K、V 切成 $T_c$ 块，每块 `[B_c, d]`。上面的 $m$、$\ell$ 变成长度 $B_r$ 的向量（每行一个），$\mathrm{acc}$ 变成 `[B_r, d]`。

<figure>
<svg viewBox="0 0 640 230" xmlns="http://www.w3.org/2000/svg" font-size="12">
<rect x="10" y="30" width="60" height="160" fill="#eef" stroke="#557"/><text x="20" y="22">Q [N,d]</text>
<rect x="10" y="70" width="60" height="40" fill="#f0a030" stroke="#557"/><text x="14" y="94">Q_i [Br,d]</text>
<rect x="110" y="10" width="200" height="40" fill="#eef" stroke="#557"/><text x="320" y="34">Kᵀ [d,N]</text>
<rect x="190" y="10" width="40" height="40" fill="#9cc3e6" stroke="#557"/><text x="192" y="65" font-size="10">K_j</text>
<rect x="110" y="70" width="200" height="40" fill="#f7f7f7" stroke="#aaa" stroke-dasharray="4,3"/>
<rect x="190" y="70" width="40" height="40" fill="#f0a030" stroke="#557"/>
<text x="112" y="130" font-size="11">S_ij = Q_i K_jᵀ [Br,Bc]：只在 SRAM 里存在</text>
<text x="112" y="146" font-size="11">虚线整行 = 朴素实现要写进 HBM 的部分</text>
<rect x="370" y="30" width="60" height="160" fill="#eef" stroke="#557"/><text x="380" y="22">V [N,d]</text>
<rect x="370" y="110" width="60" height="40" fill="#9cc3e6" stroke="#557"/><text x="376" y="134">V_j</text>
<rect x="470" y="70" width="150" height="80" fill="#f1f8f4" stroke="#2e8b57"/>
<text x="478" y="90">SRAM / 寄存器里的状态</text>
<text x="478" y="110">m_i, ℓ_i：[Br]</text>
<text x="478" y="130">acc_i：[Br, d]</text>
<text x="10" y="215">对固定的 Q_i，j 从 1 扫到 T_c；每一步读 K_j、V_j，更新 (m, ℓ, acc)，S_ij 用完即丢。扫完写出 O_i = acc/ℓ 和 L_i = m + log ℓ。</text>
</svg>
<figcaption>FlashAttention 的数据流：HBM 里只有 Q、K、V、O 和长度 N 的 L，没有 [N, N] 矩阵。</figcaption>
</figure>

核心代码（[06_flash_attention.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/06_flash_attention.py) 的 `flash_attention_fwd`，循环顺序按 FlashAttention-2：外层 Q 块，内层 K/V 块）：

```python
for i in range(0, n, br):                        # 外层：一个 Q 块 = GPU 上一个线程块
    qi = q[i:i + br]                             # qi: [br, d]
    m = np.full(qi.shape[0], -np.inf)            # 运行最大值 m: [br]
    l = np.zeros(qi.shape[0])                    # 运行和     l: [br]
    acc = np.zeros_like(qi)                      # 未归一化输出 acc: [br, d]
    for j in range(0, j_end, bc):                # 内层：扫过 K/V 块
        s = qi @ k[j:j + bc].T * scale           # s: [br, bc]，只在这里存在
        m_new = np.maximum(m, s.max(axis=1))     # [br]
        p = np.exp(s - m_new[:, None])           # [br, bc]
        alpha = np.exp(m - m_new)                # 旧状态的修正系数 [br]
        l = alpha * l + p.sum(axis=1)
        acc = alpha[:, None] * acc + p @ v[j:j + bc]
        m = m_new
    o[i:i + br] = acc / l[:, None]               # 只在最后除一次
    lse[i:i + br] = m + np.log(l)                # 反向要用的唯一统计量 L: [br]
```

几点说明：

- **块大小**由 SRAM 决定。原论文 Algorithm 1 取 $B_c = \lceil M/4d \rceil$、$B_r = \min(\lceil M/4d\rceil, d)$；FlashAttention-2 实际用 `{64,128}×{64,128}`，按 head_dim 和 GPU 共享内存手工调。
- **因果掩码（causal mask）**：解码器模型里位置 $i$ 只能看 $j \le i$。分块后，完全在对角线右上方的块整块跳过（省一半计算），只有和对角线相交的块需要逐元素掩码，左下方的块不用掩码。代码里 `j_end` 和 `if causal and j + bc > i` 就是这两条。Triton 官方教程里的 `STAGE 1 / STAGE 2` 也是同样的划分。
- 原始 FlashAttention-1 的循环顺序相反（外层 K/V、内层 Q），每个内层迭代都要把 $O_i$、$\ell_i$、$m_i$ 读出写回 HBM。FlashAttention-2 换成外层 Q 后，这些状态全程留在片上，最后写一次。今天的实现都是外层 Q。

## 反向：保存 logsumexp，重算 P

训练要反向传播（求梯度，见 [训练是怎么跑起来的](03-training.md)）。朴素实现的反向需要前向时的 $P$（`[N, N]`）。FlashAttention 不存 $P$，只存输出 $O$ 和每行一个标量 $L_i = m_i + \log \ell_i$（logsumexp）。反向时按块重新算 $S_{ij} = Q_i K_j^\top/\sqrt d$，然后 $P_{ij} = \exp(S_{ij} - L_i)$ 一步得到精确的概率，不需要再做在线 softmax。

softmax 的反向要用 $D_i = \sum_j P_{ij}\,dP_{ij}$，它恰好等于 $\mathrm{rowsum}(dO \circ O)$（$dO$ 是从上游传回来的 $O$ 的梯度，$\circ$ 是逐元素乘），只要 $O$ 和 $dO$ 就能算，不碰 $P$。于是一个块内的全部梯度：

$$
dV_j \mathrel{+}= P_{ij}^\top dO_i,\quad dP_{ij} = dO_i V_j^\top,\quad dS_{ij} = P_{ij}\circ(dP_{ij} - D_i),\quad dQ_i \mathrel{+}= dS_{ij}K_j/\sqrt d,\quad dK_j \mathrel{+}= dS_{ij}^\top Q_i/\sqrt d
$$

这多算了一遍 $QK^\top$（FLOPs 增加），但省掉了 `[N, N]` 的读写，整体更快。论文把它叫作选择性的梯度检查点（gradient checkpointing）。FlashAttention-2 的反向外层循环换成 K/V 块（每个线程块负责一列块，$dK_j, dV_j$ 留在片上），$dQ_i$ 在多个线程块之间用原子加（atomic add）累加。

实测（代码第 4 节，float64，N=512，d=64），和 PyTorch 自动求导比：

```
max|dQ_ours - dQ_torch| = 6.661e-16
max|dK_ours - dK_torch| = 6.661e-16
max|dV_ours - dV_torch| = 6.106e-16
saved for backward: O 262 KB + L 4.1 KB; a materialized P would be 2097 KB
```

## 实测：误差、峰值内存、时间

在 Apple Silicon Mac 上跑 `python 06_flash_attention.py`（总耗时约 3 秒），真实输出：

```
== 2/3. tiled forward vs naive (max abs error)
  float32  causal=False N=1000 d=64: max|O_tiled - O_naive| = 2.682e-07
  float32  causal=True  N=1000 d=64: max|O_tiled - O_naive| = 3.576e-07
  float64  causal=False N=1000 d=64: max|O_tiled - O_naive| = 5.829e-16
  float64  causal=True  N=1000 d=64: max|O_tiled - O_naive| = 1.110e-15

== 7. peak extra memory (tracemalloc, numpy float32, d=64, inputs excluded)
       N |  naive MB |  tiled MB | N*N*4 B (one S) | naive s | tiled s
    1024 |       8.3 |      0.54 |           4.0MB |   0.005 |   0.006
    2048 |      32.5 |      0.79 |          16.0MB |   0.023 |   0.021
    4096 |     129.0 |      1.30 |          64.0MB |   0.117 |   0.081
    8192 |     514.0 |      2.32 |         256.0MB |   0.318 |   0.313

== extra. vs torch scaled_dot_product_attention on mps, [1,8,2048,64]: max abs error = 4.77e-07
```

怎么读：

- 误差在 float32 下是 $10^{-7}$ 量级，float64 下是 $10^{-15}$ 量级，就是浮点舍入误差，说明分块算法是精确的。N=1000 不是 64 的倍数，最后一块不满，也验证了边界处理。
- 朴素实现的峰值内存约为 $2 \times N^2 \times 4$ 字节（S 和 P 同时存在），N 翻倍它翻 4 倍；分块实现几乎线性增长，2.32 MB 里有 2 MB 是输出 O 本身。
- 时间列每次运行会有几十毫秒的波动，只看量级。CPU 上时间差不大，因为 numpy 的分块循环在 Python 里跑，没有 SRAM/HBM 的差别可以利用。**速度收益只在 GPU 上的融合 kernel 里出现**，下面的 TODO 是在 GPU 上观察它的方法。

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>运行 Triton 官方教程 <a href="https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html">Fused Attention</a>（源码 <a href="https://github.com/triton-lang/triton/blob/main/python/tutorials/06-fused-attention.py">06-fused-attention.py</a>，实现的是 FlashAttention-2）。观察：(1) <code>_attn_fwd_inner</code> 里的 <code>m_ij</code>、<code>alpha</code>、<code>l_ij</code>、<code>acc</code> 和本篇代码逐行对应；它用 <code>exp2</code> 并把 $\log_2 e$ 折进 <code>qk_scale</code>，因为硬件的 2 为底指数更快；(2) 因果掩码分 <code>STAGE 1</code>（对角线左侧，无掩码）和 <code>STAGE 2</code>（对角线块，有掩码）；(3) 教程自带的 benchmark 输出 TFLOPs/s，对比 head_dim 64/128、causal 开关、不同 N 下与 PyTorch 朴素实现的差距，并用 <code>torch.cuda.max_memory_allocated()</code> 对比峰值显存。</div>

## 在 GPU 上写成一个融合 kernel：Triton 与 torch.compile

上面的 numpy 代码在 CPU 上没有速度收益，因为 HBM 与 SRAM 的区别只有在 GPU kernel 里才能控制。把它变成真正的 FlashAttention，需要满足一条：**整个内层循环在一个 kernel 里完成**，S 块、$m$、$\ell$、acc 都留在寄存器或共享内存里。今天有三条路：

- **CUDA C++ / CuTe**：FA2/FA3 用 CUTLASS 的 C++ 模板写，FA4 用 Python 里的 CuTe-DSL。控制最细（warp 专门化、TMA、寄存器重分配），开发成本最高。
- **Triton**：OpenAI 的 Python DSL。你写的是"一个程序实例处理一块"的代码：`tl.load` 读一块到片上、`tl.dot` 做块矩阵乘、`tl.max`/`tl.exp2` 做逐行运算，线程如何分工、共享内存怎么排布由编译器决定。官方教程 [Fused Attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) 就是 FA2 的 Triton 版本，`_attn_fwd_inner` 的循环体和本篇代码逐行对应；FA2 论文也写明"外层循环换成 Q、沿序列维度并行"最早来自 Phil Tillet 的 Triton 实现。
- **torch.compile**：PyTorch 2 的编译入口。按 [官方文档](https://docs.pytorch.org/docs/stable/torch.compiler.html)，TorchDynamo 抓取 Python 里的计算图，AOT Autograd 同时抓取反向图，默认后端 TorchInductor 在 NVIDIA/AMD/Intel GPU 上生成 Triton kernel。它擅长把逐元素运算融合在一起，但不会自己"发明"在线 softmax；注意力通常直接调用 `scaled_dot_product_attention`，由它派发到 FlashAttention 等手写 kernel。

需要改注意力分数（相对位置偏置、滑动窗口、文档掩码、软截断）又不想手写 kernel 时，用 PyTorch 的 [FlexAttention](https://pytorch.org/blog/flexattention/)：你写一个 `score_mod(score, b, h, q_idx, kv_idx)` 或掩码函数，torch.compile 把它下沉（lower）成一个融合的 FlashAttention 风格 kernel，不物化额外的 `[N, N]` 内存，反向自动生成，并能按块掩码跳过整块。它就是"在线 softmax 循环 + 在 S 块上插入你的函数"。

## 今天的生产 kernel：FA2 → FA3 → FA4 各改了什么

算法本身（分块 + 在线 softmax + 重算反向）从 2022 年起没变。之后每一代都是为了**让新硬件上的 kernel 接近矩阵乘法的峰值算力**，改的是工作划分和流水线。理解它们只需要一个事实：GPU 的矩阵乘法单元（Tensor Core）每代翻倍，而算指数、做逐元素运算的单元涨得慢。

表里会出现几个 GPU 术语（详见 [GPU 性能模型](05-gpu-performance-model.md)）：流式多处理器（Streaming Multiprocessor，SM）是 GPU 上独立调度的计算单元，A100 有 108 个、H100 SXM 有 132 个；线程束（warp）是 32 个同步执行的线程，warpgroup 是 4 个相邻 warp；线程块（thread block，NVIDIA 文档也叫 CTA，Cooperative Thread Array）是被分到一个 SM 上的一组 warp；MMA（Matrix Multiply-Accumulate）指 Tensor Core 上的一次块矩阵乘加；FMA（Fused Multiply-Add）是普通浮点单元上的乘加指令。

| 版本 | 硬件 | 瓶颈 | 改动 | 论文自述结果 |
|---|---|---|---|---|
| FlashAttention-2（2023） | A100 | 非矩阵乘法运算贵：A100 FP16 矩阵乘 312 TFLOPs/s，非矩阵乘 FP32 只有 19.5 TFLOPs/s（每个非矩阵乘 FLOP 贵 16 倍）；长序列时 batch×头数不够填满 108 个 SM | 只在最后除一次 $\ell$；反向只存 $L$；外层循环换成 Q 块并在序列维度上并行；warp 之间切分 Q 而不是 K，避免经共享内存做归约 | 比 FA1 约快 2 倍，A100 上达理论峰值 50–73% |
| FlashAttention-3（2024） | H100 | H100 FP16 矩阵乘 989 TFLOPs/s，指数等特殊函数只有 3.9 TFLOPs/s；head_dim 128 时指数运算时间可达矩阵乘的一半 | 生产者/消费者 warp 专门化（warp specialization）：生产者 warp 只用 TMA（Tensor Memory Accelerator，异步拷贝单元）搬数据，消费者 warp 只算；两个 warpgroup "乒乓"调度，一个做 softmax 时另一个做矩阵乘；FP8 用分块量化 + Hadamard 变换（incoherent processing）降误差 | FP16 达 740 TFLOPs/s（75% 利用率），FP8 接近 1.2 PFLOPs/s；FP8 误差比基线 FP8 注意力低 2.6 倍 |
| FlashAttention-4（2026） | B200/GB200 | B200 FP16/BF16 稠密矩阵乘约 2.25 PFLOPS（按 DGX B200 整机规格 ÷ 8 推算，见 [05 篇](05-gpu-performance-model.md)；H100 约 1 PFLOPS），共享内存带宽和指数单元基本没涨，论文分析指数和共享内存流量比矩阵乘多耗时 25–60% | 用 FMA 单元上的多项式近似软件模拟一部分指数；**条件重缩放**：kernel 用以 2 为底的指数 `exp2`，分数先乘 $\log_2 e$；只有最大值涨幅超过阈值 $\tau$（论文取 8，对应缩放因子 $2^8=256$）才更新 $m$ 并缩放 acc，否则继续用旧的 $m$；反向用 256 KB/SM 的 Tensor Memory 和 2-CTA MMA 减共享内存流量和原子加；全部用 Python 里的 CuTe-DSL 编写 | B200 BF16 达 1613 TFLOPs/s（71% 利用率），比 cuDNN 9.13 快至多 1.3 倍，比 Triton 快 2.7 倍；编译速度快 20–30 倍 |

FA4 的条件重缩放（论文 3.1.4 节）可以直接在本篇代码里验证（第 5 节）。代码和 FA4 一样先把分数乘 $\log_2 e$ 换到以 2 为底，再用 $2^{s-m}$ 代替 $e^{s-m}$，结果不变。为什么跳过重缩放仍然正确？因为 $\ell$ 和 acc 只要以**同一个**基准 $m'$ 累加，最后的比值 $\mathrm{acc}/\ell$ 和基准无关；不更新 $m$ 的唯一风险是 $2^{s-m'}$ 大于 1，阈值 $\tau=8$ 保证它不超过 $2^8=256$，FP32 累加器装得下。实测（随机数据，一行 4096 个分数，64 个块）：

```
always     : rescales=  4/64 blocks, max abs error=5.20e-17
conditional: rescales=  0/64 blocks, max abs error=5.55e-17
```

随机数据下最大值本来就很快稳定，只有 4 次重缩放；条件版本一次都不需要，误差一样。在 GPU 上，跳过的是整个 `[B_r, d]` 累加器的乘法和 warp 内的分支。

## 解码：Flash-Decoding（split-K）

推理的解码（decode）阶段每步每条序列只有 1 个新的查询 token（见 [推理：prefill、decode 与 KV 缓存](04-inference-kv-cache.md)），Q 是 `[1, d]`，K、V 是整个 KV 缓存 `[N, d]`。FlashAttention 按 batch × 头 × Q 块分配线程块，此时 Q 只有一块。Flash-Decoding 的博客（Dao et al., 2023）指出：batch 为 1 时 FlashAttention 用不到 GPU 的 1%（A100 有 108 个 SM）。

Flash-Decoding 增加了一个并行维度：**沿 KV 的序列长度切分**。

1. 把 K/V 切成若干段（只是视图，不拷贝）；
2. 每段独立跑一遍 FlashAttention（可以在不同 SM 上并行），输出这一段归一化后的部分结果 $o^{(s)}$ 和这一段的 logsumexp $L^{(s)}$；
3. 一个小的归约 kernel 用 $L^{(s)}$ 给各段加权：$w_s = e^{L^{(s)}} / \sum_t e^{L^{(t)}}$，$o = \sum_s w_s\, o^{(s)}$。

第 3 步就是在线 softmax 在"段"这一层又用了一次：$e^{L^{(s)}}$ 正是第 $s$ 段的 softmax 分母。代码第 6 节（N=32768，16 段）误差 3.12e-17。博客在 CodeLlama-34B 上测得长序列解码最多快 8 倍，注意力本身最多快 50 倍。这种切分在矩阵乘法里叫 split-K。

<div class="callout prod"><strong>生产中怎么做：</strong>
<ul>
<li><strong>训练</strong>：PyTorch 的 <code>scaled_dot_product_attention</code> 在 CUDA 上会派发到 FlashAttention 后端；Megatron 等训练框架在 Hopper 上用 FA3 或 cuDNN 的融合注意力，Blackwell 上用 FA4 / cuDNN。你几乎不会自己写前向反向。</li>
<li><strong>推理</strong>：vLLM V1 的 attention backend 有 FlashAttention、FlashInfer 等，按硬件和模型选择；prefill 和 decode 在同一个批次里混合（见 <a href="/llm-fundamentals/serving-systems/">推理服务系统</a>），kernel 同时处理"每条序列不同长度、KV 在分页块里"的情况，这需要 kernel 按块表（block table）间接寻址 K/V，而不是假设连续存储。Qwen4-35B-A3B 的部署分析记录 vLLM 用 FlashInfer kernel。</li>
<li><strong>新架构</strong>：稀疏注意力（DeepSeek-V4 的 CSA/HCA、Qwen 的 QSA）只对选中的块做注意力，块内仍是同样的在线 softmax，只是 K/V 块的下标来自索引器而不是连续的 j。DeepSeek-V4 技术报告（<a href="https://arxiv.org/abs/2606.19348">arXiv 2606.19348</a>）说明它们的稀疏注意力 kernel 与 KV 缓存布局协同设计（每块原始 token 数取压缩率 $m, m'$ 的最小公倍数的倍数），kernel 用 TileLang 编写。见 <a href="/llm-fundamentals/sparse-attention/">稀疏注意力</a>。</li>
<li><strong>精度</strong>：FP8 注意力（FA3 的分块量化）在推理中常用；训练里注意力通常仍用 BF16，FP8 训练主要用于矩阵乘层。</li>
</ul></div>

## 读论文时怎么定位

一篇"更快的注意力 kernel"论文通常落在下面某一类，先判断它属于哪类：

- **同一个精确算法，换硬件或换工作划分**（FA2/3/4、各家 vendor kernel）：看它在目标 GPU 上相对 FA 最新版 / cuDNN 的 TFLOPs/s，看是否覆盖 causal、GQA、变长序列、分页 KV、反向。只测前向、只测固定长度的结果离生产很远。
- **数值格式**（FP8/FP4 注意力、量化 KV）：看误差怎么量（对整模型的精度影响，而不只是单算子误差），看 softmax 和累加器用什么精度。
- **改变算法语义**（稀疏、线性、压缩注意力）：它已经不是精确注意力了，问题变成"模型质量损失多少、需不需要重新训练"。这类论文的 kernel 往往仍复用在线 softmax，判断它的实现难度时看 K/V 是否按块连续、块下标是否在 kernel 启动前已知。
- **解码专用**（Flash-Decoding 类、split-K 的调度）：看 batch 小、序列长的区间，看归约开销和与分页 KV 的兼容性。

核心 tradeoff 永远是：多算一点（重算、多项式指数、额外归约）换更少的 HBM 或共享内存流量，以及在 Tensor Core 忙的时候让其他单元也忙。

## 动手练习

1. **块大小与内存**：改 `memory_benchmark` 里的 `128, 128` 为 `32, 32` 和 `512, 512`。本机实测分块版本峰值内存：32×32 时 N=1024→8192 为 0.30→2.07 MB，512×512 时为 4.39→6.17 MB（每个 `[512, 512]` float32 临时数组 1 MB，`s`、`p` 和中间结果同时存在约 4 个），始终远小于朴素版本的 8.3→514 MB。32×32 时 Python 循环次数多 16 倍，tiled 时间升到约 2 秒（N=8192）。用 `check_forward` 换块大小可以确认误差不变。
2. **FA1 循环顺序**：写一个外层 K/V、内层 Q 的版本，每次内层迭代都把 $m_i, \ell_i, O_i$（已归一化）读出、更新、写回一个 `[N]`/`[N,d]` 的数组。预期：结果与 FA2 版本误差在 $10^{-7}$（float32），并能数出它对 O 的读写次数是 $T_c$ 倍。
3. **有意思的输入**：把条件重缩放实验的分数改成递增序列（例如 `s = np.linspace(0, 200, n)`）。预期：`always` 模式每块都重缩放（63 次），`conditional` 模式只在累计涨幅超过 8 时重缩放（每块涨约 3.1，大约每 3 块一次，本机实测 21 次），误差仍在 $10^{-16}$ 量级。
4. **解码分段数**：在 `flash_decoding` 里把段数从 1 改到 256。预期：误差都在 $10^{-16}$ 量级；思考在 GPU 上段数太多时归约 kernel 的开销和每段工作量太小的问题。

## 延伸阅读

- Tri Dao et al. [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)（NeurIPS 2022），Algorithm 1、定理 2、附录 B 的反向。
- Tri Dao. [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)，第 3 节。
- Jay Shah et al. [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)。
- Ted Zadouri et al. [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](https://arxiv.org/abs/2603.05451)（MLSys 2026），3.1.3 节的指数模拟、3.1.4 节的条件重缩放。
- Tri Dao et al. [Flash-Decoding for long-context inference](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)（Stanford CRFM 博客）。
- Maxim Milakov, Natalia Gimelshein. [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)。
- Zihao Ye. [From Online Softmax to FlashAttention](https://courses.cs.washington.edu/courses/cse599m/23sp/notes/flashattn.pdf)（本篇讲解顺序的来源）。
- Triton 教程 [Fused Attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)；PyTorch 博客 [FlexAttention](https://pytorch.org/blog/flexattention/)；[torch.compiler 文档](https://docs.pytorch.org/docs/stable/torch.compiler.html)。
