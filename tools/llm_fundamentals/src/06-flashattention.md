---
title: FlashAttention：分块计算与在线 softmax
desc: 为什么朴素注意力要把 [seq, seq] 分数矩阵写进显存；在线 softmax 的逐步推导；FlashAttention 前向、靠重算的反向；FA2/FA3/FA4 各改了什么；解码时的 Flash-Decoding。附可运行的分块实现与内存实测。
date: 2026/12/26
---

## 这一篇解决什么问题

注意力（attention）的数学定义里有一个 `[seq, seq]` 的分数矩阵。朴素实现把它整块写进 GPU 显存（高带宽显存，High Bandwidth Memory，HBM）再读回来，序列一长，显存占用按 $T^2$ 涨，读写带宽也被它吃掉。FlashAttention 不改变计算结果（是精确注意力，不是近似），只改变计算顺序：把 Q、K、V 切成小块，在片上 SRAM（每个计算单元自带的共享内存和寄存器，容量约百 KB 级，带宽远高于 HBM）里算完一块就丢，靠"在线 softmax"把各块的结果正确地拼起来。2026 年所有主流训练框架和推理引擎（vLLM、SGLang、Megatron）跑的注意力 kernel 大多建立在这套分块 + 在线 softmax 的思路上（FlashAttention 本身或 FlashInfer 等同类实现）。

读完你能：

- 说清朴素注意力的显存和带宽瓶颈在哪，并用一个真实模型的配置算出分数矩阵有多大；
- 手推在线 softmax（运行最大值 $m$、运行和 $\ell$、累加器重缩放），并用一个 6 个数的例子逐步验证；
- 读懂 FlashAttention 的前向算法和"保存 logsumexp、反向时重算"的反向算法；
- 说出 FlashAttention-2/3/4 和 Flash-Decoding 分别针对什么硬件瓶颈改了什么；
- 自己跑一个纯 numpy 的分块实现，看它和朴素实现的误差、峰值内存差多少。

**预计用时：** 全篇约 11 小时（阅读 4 + 动手 7）；两周核心路线只读其中一部分，见 [00 篇路线图](00-overview.md)。

前置：[GPU 性能模型](05-gpu-performance-model.md) 里的 HBM / SRAM、算术强度；[从零写一个 GPT](02-gpt-from-scratch.md) 里的注意力公式。没接触过机器学习的读者先读 [机器学习从零开始](01a-ml-basics.md)。本篇以注意力算法为主，后半有一节讲 Triton 编程模型（以融合 RMSNorm 为例）、torch.compile 与图中断，以及什么时候值得手写 kernel。

讲解顺序参考 Zihao Ye 的课程笔记 [From Online Softmax to FlashAttention](https://courses.cs.washington.edu/courses/cse599m/23sp/notes/flashattn.pdf)（UW CSE 599M）：先看三遍扫描的安全 softmax，再把它压成两遍（在线 softmax），最后发现我们要的其实是 $O$ 而不是 softmax 本身，于是可以压成一遍，这一遍就是 FlashAttention。

## 朴素注意力：一个 [T, T] 矩阵进出显存

先回忆单个注意力头要算什么：每个查询位置 $i$ 对所有键位置 $j$ 打分，分数做 softmax 变成权重，再对值向量加权求和。

$$
S = \frac{QK^\top}{\sqrt{d}},\qquad P = \mathrm{softmax}(S)\ (\text{按行}),\qquad O = PV
$$

- $Q, K, V$：形状 `[T, d_h]`，$T$ 是序列长度，$d_h$ 是每个头的维度（head_dim，常见 64–256）；
- $S$：分数矩阵 `[T, T]`，$S_{ij}$ 是第 $i$ 个查询和第 $j$ 个键的点积；
- $P$：对 $S$ 每一行做 softmax 后的权重 `[T, T]`，每行和为 1；
- $O$：输出 `[T, d_h]`。

softmax 对一行 $x = (x_1,\dots,x_T)$ 的定义是 $\mathrm{softmax}(x)_j = e^{x_j} / \sum_k e^{x_k}$。实际实现都先减去行最大值 $m=\max_k x_k$ 再取指数，结果不变，但避免 $e^{x}$ 溢出（FP16 最大约 65504，$x>11$ 时 $e^x$ 就溢出）。这叫安全 softmax（safe softmax），它要三遍扫描：一遍求最大值，一遍求 $\sum e^{x_k-m}$，一遍写出每个 $e^{x_j-m}/\sum$。

朴素实现（PyTorch 里一行一行写出来就是这样）是三个独立的 kernel：

1. `S = Q @ K.T`：从 HBM 读 Q、K，**把 `[T, T]` 的 S 写回 HBM**；
2. `P = softmax(S)`：**读 S，写 P**，又是两次 `[T, T]` 的 HBM 读写；
3. `O = P @ V`：**读 P** 和 V，写 O。

FlashAttention 论文（Dao et al., 2022）的定理 2 给了量级：朴素注意力的 HBM 访问量是 $\Theta(T d_h + T^2)$，FlashAttention 是 $\Theta(T^2 d_h^2 / M)$，$M$ 是 SRAM 大小。$d_h$ 取 64–128、$M$ 约 100 KB 时，$d_h^2/M$ 远小于 1。论文在 A100 上测 GPT-2 medium（序列 1024，head_dim 64，16 头，batch 64）前向+反向：朴素注意力 HBM 读写 40.3 GB、41.7 ms；FlashAttention 4.4 GB、7.3 ms，而它的 FLOPs 反而更多（75.2 vs 66.6 GFLOPs，多出来的是反向重算）。瓶颈是读写，不是算力。

### 用 2026 年的模型算一下 S 有多大

以 Qwen4-35B-A3B 为例（配置取自部署分析论文 [arXiv 2612.17856](https://arxiv.org/abs/2612.17856)）：40 层里只有 10 层是有 KV 缓存的稀疏注意力（QSA）层，每层 16 个查询头、2 个 KV 头，head_dim = 256；其余 30 层是 Gated DeltaNet（GDN）线性注意力，没有 `[T, T]` 矩阵（见 [线性注意力](13-linear-attention-hybrid.md)）。假设在这样一层里对 32K token 的提示做稠密的注意力 prefill（实际的 QSA 每个查询只选最多 2,048 个 token，这里只是为了算出"如果做稠密注意力"的规模）：

$$
\text{S 的大小} = \underbrace{16}_{\text{头}} \times \underbrace{32768^2}_{T^2} \times 4\ \text{字节 (FP32)} \approx 68.7\ \text{GB}
$$

单层、单条序列就接近一张 H100 SXM（80 GB）的全部显存。而 Q、K、V 本身只有 $32768 \times (16+2+2) \times 256 \times 2$ 字节 ≈ 336 MB。分数矩阵比输入大两个数量级，而且它只是中间结果，算完就没用了。作为对照，经典的 Llama-3.1-8B（32 个查询头，head_dim 128）在 32K 下 S 是 $32\times 32768^2\times 4$ ≈ 137 GB/层。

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

这就是 Milakov & Gimelshein 2018 年的 [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)。它把三遍扫描压成两遍（第一遍同时得到 $m$ 和 $\ell$，第二遍写出概率）。但 softmax 的输出 $P$ 本身还是 `[T, T]`，仍然要写出去。

### 第二步：我们要的不是 P，是 O = PV

注意力最终只要 $O$ 的第 $i$ 行 $o_i = \sum_j P_{ij} v_j$（$v_j$ 是 V 的第 $j$ 行，形状 `[d_h]`）。对 $o_i$ 用同样的技巧：维护一个**未归一化**的累加器

$$
\mathrm{acc} = \sum_{k\ \text{已见}} e^{x_k - m}\, v_k \quad(\text{形状 } [d_h])
$$

它和 $\ell$ 一样以当前 $m$ 为基准，所以 $m$ 变大时一样乘 $\alpha$：

$$
\mathrm{acc}_{\text{new}} = \alpha\cdot \mathrm{acc} + \sum_j e^{\,x^{(b)}_j - m_{\text{new}}}\, v^{(b)}_j
$$

扫完整行后 $o_i = \mathrm{acc}/\ell$。一遍扫描，不需要任何 `[T]` 长度的中间结果，更不需要 `[T, T]`。每一块只需要：读入这一块的 K、V，算出这一块的分数，更新三个状态 $(m, \ell, \mathrm{acc})$，然后把分数丢掉。

下面的交互图是一个 Q 块里的一行扫过 4 个 K/V 块的全过程。每一步看 $m$ 是否变大、$\alpha$ 是多少、$\ell$ 和 $\mathrm{acc}$ 怎么变，最后 $\mathrm{acc}/\ell$ 等于一次性计算的结果。

<div class="viz" id="viz-06-flash-tiles"></div>
<script src="/llm-fundamentals/assets/06-flash-tiles.js"></script>

试一试：在出现新最大值的那一步之前，先预测 $\alpha$ 会小于 1 还是等于 1、$\ell$ 会变大还是先被缩小，再单步核对。

## FlashAttention 前向：把一行推广到一块

GPU 上不是一行一行算，而是一块一块算，因为矩阵乘法要喂给 Tensor Core 才快。把 Q 按行切成 $T_r$ 块，每块 `[B_r, d_h]`；把 K、V 切成 $T_c$ 块，每块 `[B_c, d_h]`。上面的 $m$、$\ell$ 变成长度 $B_r$ 的向量（每行一个），$\mathrm{acc}$ 变成 `[B_r, d_h]`。

<figure>
<svg viewBox="0 0 640 250" width="100%" xmlns="http://www.w3.org/2000/svg" font-size="12">
<rect x="10" y="30" width="60" height="160" fill="#eef" stroke="#557"/><text x="20" y="22">Q [T,d_h]</text>
<rect x="10" y="70" width="60" height="40" fill="#f0a030" stroke="#557"/><text x="14" y="94">Q_i [Br,d_h]</text>
<rect x="110" y="10" width="200" height="40" fill="#eef" stroke="#557"/><text x="320" y="34">Kᵀ [d_h,T]</text>
<rect x="190" y="10" width="40" height="40" fill="#9cc3e6" stroke="#557"/><text x="192" y="65" font-size="10">K_j</text>
<rect x="110" y="70" width="200" height="40" fill="#f7f7f7" stroke="#aaa" stroke-dasharray="4,3"/>
<rect x="190" y="70" width="40" height="40" fill="#f0a030" stroke="#557"/>
<text x="112" y="130" font-size="11">S_ij = Q_i K_jᵀ [Br,Bc]：只在 SRAM 里存在</text>
<text x="112" y="146" font-size="11">虚线整行 = 朴素实现要写进 HBM 的部分</text>
<rect x="370" y="30" width="60" height="160" fill="#eef" stroke="#557"/><text x="380" y="22">V [T,d_h]</text>
<rect x="370" y="110" width="60" height="40" fill="#9cc3e6" stroke="#557"/><text x="376" y="134">V_j</text>
<rect x="470" y="70" width="150" height="80" fill="#f1f8f4" stroke="#2e8b57"/>
<text x="478" y="90">SRAM / 寄存器里的状态</text>
<text x="478" y="110">m_i, ℓ_i：[Br]</text>
<text x="478" y="130">acc_i：[Br, d_h]</text>
<text x="10" y="215">对固定的 Q_i，j 从 1 扫到 T_c；每一步读 K_j、V_j，更新 (m, ℓ, acc)，S_ij 用完即丢。</text>
<text x="10" y="235">扫完写出 O_i = acc/ℓ 和 lse_i = m + log ℓ。</text>
</svg>
<figcaption>FlashAttention 的数据流：HBM 里只有 Q、K、V、O 和长度 T 的 lse，没有 [T, T] 矩阵。</figcaption>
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

- **块大小**由 SRAM 决定。原论文 Algorithm 1 取 $B_c = \lceil M/4d_h \rceil$、$B_r = \min(\lceil M/4d_h\rceil, d_h)$；FlashAttention-2 实际用 `{64,128}×{64,128}`，按 head_dim 和 GPU 共享内存手工调。
- **因果掩码（causal mask）**：解码器模型里位置 $i$ 只能看 $j \le i$。分块后，完全在对角线右上方的块整块跳过（省一半计算），只有和对角线相交的块需要逐元素掩码，左下方的块不用掩码。代码里 `j_end` 和 `if causal and j + bc > i` 就是这两条。Triton 官方教程里的 `STAGE 1 / STAGE 2` 也是同样的划分。
- 原始 FlashAttention-1 的循环顺序相反（外层 K/V、内层 Q），每个内层迭代都要把 $O_i$、$\ell_i$、$m_i$ 读出写回 HBM。FlashAttention-2 换成外层 Q 后，这些状态全程留在片上，最后写一次。今天的实现都是外层 Q。

## 反向：保存 logsumexp，重算 P

训练要反向传播（求梯度，见 [训练是怎么跑起来的](03-training.md)）。朴素实现的反向需要前向时的 $P$（`[T, T]`）。FlashAttention 不存 $P$，只存输出 $O$ 和每行一个标量 $\mathrm{lse}_i = m_i + \log \ell_i$（logsumexp）。反向时按块重新算 $S_{ij} = Q_i K_j^\top/\sqrt{d_h}$，然后 $P_{ij} = \exp(S_{ij} - \mathrm{lse}_i)$ 一步得到精确的概率，不需要再做在线 softmax。

softmax 的反向（推导见 [03 篇](03-training.md) 第 3.2 节"线性层 + softmax 交叉熵的手写反向"）：对一行 $p = \mathrm{softmax}(s)$，若已知 $dp = \partial \mathcal{L}/\partial p$，则

$$
dS_{ij} = P_{ij}\,\big(dP_{ij} - \Delta_i\big),\qquad \Delta_i = \sum_j P_{ij}\,dP_{ij}
$$

$\Delta_i$ 看起来要整行 $P$。但 $dP = dO\,V^\top$，即 $dP_{ij} = do_i \cdot v_j$（$do_i$ 是 $dO$ 的第 $i$ 行 `[d_h]`，$v_j$ 是 $V$ 的第 $j$ 行），代进去交换求和顺序：

$$
\Delta_i = \sum_j P_{ij}\,(do_i\cdot v_j) = do_i\cdot\Big(\sum_j P_{ij} v_j\Big) = do_i\cdot o_i
$$

最后一步用的是前向定义 $o_i=\sum_j P_{ij}v_j$。所以 $\Delta = \mathrm{rowsum}(dO \circ O)$，形状 `[T]`，反向开始前用一个小 kernel 从 $O$ 和 $dO$ 算出来，不碰 $P$。于是一个块内的全部梯度：

$$
dV_j \mathrel{+}= P_{ij}^\top dO_i,\quad dP_{ij} = dO_i V_j^\top,\quad dS_{ij} = P_{ij}\circ(dP_{ij} - \Delta_i),\quad dQ_i \mathrel{+}= dS_{ij}K_j/\sqrt{d_h},\quad dK_j \mathrel{+}= dS_{ij}^\top Q_i/\sqrt{d_h}
$$

这多算了一遍 $QK^\top$（FLOPs 增加），但省掉了 `[T, T]` 的读写，整体更快。论文把它叫作选择性的梯度检查点（gradient checkpointing）。FlashAttention-2 的反向外层循环换成 K/V 块（每个线程块负责一列块，$dK_j, dV_j$ 留在片上），$dQ_i$ 在多个线程块之间用原子加（atomic add）累加。

按 kernel 顺序：读 $Q_i, K_j, V_j, dO_i, \mathrm{lse}_i, \Delta_i$ → 重算 $S_{ij}, P_{ij}$ → $dV_j$ → $dP_{ij}$ → $dS_{ij}$ → $dQ_i, dK_j$。每个块都只用到 `[B_r, B_c]` 的临时量。

实测（代码第 4 节，float64，T=512，d_h=64），和 PyTorch 自动求导比：

```
max|dQ_ours - dQ_torch| = 6.661e-16
max|dK_ours - dK_torch| = 6.661e-16
max|dV_ours - dV_torch| = 6.106e-16
saved for backward: O 262 KB + L 4.1 KB; a materialized P would be 2097 KB
```

## 实测：误差、峰值内存、时间

在 Apple Silicon Mac 上跑 `python 06_flash_attention.py`（总耗时约 3 秒），真实输出（脚本打印里的 `N`、`d` 就是本文的 $T$、$d_h$，`L` 是 lse）：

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

- 误差在 float32 下是 $10^{-7}$ 量级，float64 下是 $10^{-15}$ 量级，就是浮点舍入误差，说明分块算法是精确的。T=1000 不是 64 的倍数，最后一块不满，也验证了边界处理。
- 朴素实现的峰值内存约为 $2 \times T^2 \times 4$ 字节（S 和 P 同时存在），T 翻倍它翻 4 倍；分块实现几乎线性增长，2.32 MB 里有 2 MB 是输出 O 本身。
- 时间列每次运行会有几十毫秒的波动，只看量级。CPU 上时间差不大，因为 numpy 的分块循环在 Python 里跑，没有 SRAM/HBM 的差别可以利用。**速度收益只在 GPU 上的融合 kernel 里出现**，下面的 TODO 是在 GPU 上观察它的方法。

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>运行 Triton 官方教程 <a href="https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html">Fused Attention</a>（源码 <a href="https://github.com/triton-lang/triton/blob/main/python/tutorials/06-fused-attention.py">06-fused-attention.py</a>，实现的是 FlashAttention-2）。观察：(1) <code>_attn_fwd_inner</code> 里的 <code>m_ij</code>、<code>alpha</code>、<code>l_ij</code>、<code>acc</code> 和本篇代码逐行对应；它用 <code>exp2</code> 并把 $\log_2 e$ 折进 <code>qk_scale</code>，因为硬件的 2 为底指数更快；(2) 因果掩码分 <code>STAGE 1</code>（对角线左侧，无掩码）和 <code>STAGE 2</code>（对角线块，有掩码）；(3) 教程自带的 benchmark 输出 TFLOPs/s，对比 head_dim 64/128、causal 开关、不同序列长度 T 下与 PyTorch 朴素实现的差距，并用 <code>torch.cuda.max_memory_allocated()</code> 对比峰值显存。</div>

## 在 GPU 上写成一个融合 kernel：Triton 与 torch.compile

上面的 numpy 代码在 CPU 上没有速度收益，因为 HBM 与 SRAM 的区别只有在 GPU kernel 里才能控制。把它变成真正的 FlashAttention，需要满足一条：**整个内层循环在一个 kernel 里完成**，S 块、$m$、$\ell$、acc 都留在寄存器或共享内存里。今天有三条路：CUDA C++/CuTe、Triton、torch.compile。下面先用一个比注意力简单得多的算子讲清 Triton 的编程模型，再讲 torch.compile，最后讲什么时候值得手写。

### Triton 入门：一个融合 RMSNorm kernel {#triton-intro}

均方根归一化（Root Mean Square Normalization，RMSNorm）对每一行 $x$（`[D]`）算 $y = x / \sqrt{\mathrm{mean}(x^2)+\epsilon} \odot w$。PyTorch eager 写法 `x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w` 会启动约 5 个 kernel，每个都把 `[rows, D]` 读写一遍 HBM；它的算术强度不到 1 FLOP/字节（[05 篇](05-gpu-performance-model.md)），纯带宽受限，所以融合成一个 kernel（读一次 x、写一次 y）就是上限。

Triton 的编程模型：你写的函数是**一个程序实例（program instance）**的代码，启动时指定一个网格（grid），每个实例用 `tl.program_id(0)` 知道自己是第几个；实例内部操作的是**块（block）**——一次 `tl.load` 读进一整个向量或矩阵块，线程怎么分工、是否用共享内存、向量化宽度由编译器决定。下面是骨架（按 Triton 官方教程 [Layer Normalization](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html) 的结构改写为 RMSNorm）：

```python
import triton, triton.language as tl

@triton.autotune(                                   # 自动调参：对每个新的 D 试几组配置，记住最快的
    configs=[triton.Config({"BLOCK": b}, num_warps=w)
             for b in (256, 1024, 4096) for w in (2, 4, 8)],
    key=["D"],                                      # D 变了才重新调
)
@triton.jit
def rmsnorm_fwd(X, W, Y, stride, D, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)                          # 一个实例处理一行；grid = (rows,)
    X += row * stride; Y += row * stride
    acc = tl.zeros([BLOCK], dtype=tl.float32)       # 累加器用 FP32，输入可以是 BF16
    for off in range(0, D, BLOCK):                  # 第一遍：平方和
        cols = off + tl.arange(0, BLOCK)            # [BLOCK] 个列下标
        mask = cols < D                             # 尾块越界的列屏蔽掉
        x = tl.load(X + cols, mask=mask, other=0.).to(tl.float32)
        acc += x * x
    rstd = 1 / tl.sqrt(tl.sum(acc, axis=0) / D + eps)
    for off in range(0, D, BLOCK):                  # 第二遍：归一化、乘权重、写回
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        x = tl.load(X + cols, mask=mask, other=0.).to(tl.float32)
        w = tl.load(W + cols, mask=mask)
        tl.store(Y + cols, (x * rstd * w).to(Y.dtype.element_ty), mask=mask)

# 调用：rmsnorm_fwd[(rows,)](x, w, y, x.stride(0), D, 1e-6)   # x, y: [rows, D]
```

三个要点：

- **块（tile）**：`BLOCK` 是编译期常量（`tl.constexpr`），决定一次 `tl.load` 读多少个元素、寄存器里放多大的向量。D=4096、BLOCK=4096 时一行一次读完，第二遍的 `tl.load` 通常命中 L1/L2，HBM 流量接近\"读一次写一次\"。
- **掩码（mask）**：D 不是 BLOCK 的整数倍时，最后一块有越界的下标；`mask=cols<D` 让越界位置不读（填 `other`）不写。FlashAttention 的因果掩码和尾块处理用的是同一个机制。
- **自动调参（autotune）**：`@triton.autotune` 第一次遇到新的 `key`（这里是 D）时把每个 `Config` 都跑一遍计时，之后缓存最快的。`num_warps` 决定一个实例用几个 warp（每 warp 32 线程）。代价是首次调用慢；推理引擎会在启动时预热。

本机没法跑 Triton，但分块 + 掩码的逻辑可以在 numpy 里逐行模拟并验证。[06_torch_compile_rmsnorm.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/06_torch_compile_rmsnorm.py) 第 1 节用 D=1000、BLOCK=128（最后一块只有 104 列有效）：

```
== 1. numpy 模拟 Triton 分块 + 掩码（D=1000 不是 BLOCK=128 的倍数）
  max|tiled - ref| = 4.768e-07
```

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>把上面的骨架补全为可运行脚本（输入 <code>x: [8192, 4096]</code> BF16），对比 PyTorch eager、<code>torch.compile</code> 和 Triton 版本的耗时，用 <code>2 × rows × D × 2 字节 / 耗时</code> 算有效带宽并与 H100 SXM 的 3.35 TB/s 比较；预期 Triton 与 compile 版本都能到带宽的大部分，eager 明显更低。再读官方教程 <a href="https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html">Fused Softmax</a>，它是同一结构（一行一个实例、掩码、行内归约），然后回到 <a href="https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html">Fused Attention</a>：那里的实例处理的是一个 Q 块，内层循环就是本篇的在线 softmax。</div>

### torch.compile：自动融合与图中断 {#torch-compile}

按 [官方文档](https://docs.pytorch.org/docs/stable/torch.compiler.html)，`torch.compile(fn)` 分三步：TorchDynamo 在 Python 字节码层面抓出张量运算图（FX graph），AOT Autograd 同时生成反向图，后端 TorchInductor 做融合并生成代码（NVIDIA/AMD/Intel GPU 上是 Triton kernel，CPU 上是 C++/OpenMP）。上面的 RMSNorm 交给它，它会自动生成一个和手写骨架类似的融合 kernel。

**图中断（graph break）**：Dynamo 遇到无法放进图的 Python 代码时，把函数切成几段图，中间回到 Python 解释执行。常见原因：`print`/日志等副作用、`.item()`/`.tolist()` 把张量值拉回 Python 并用于 `if`（数据依赖的控制流）、调用不支持的第三方库。每次中断都意味着前后两段不能融合，还多一次 GPU→CPU 同步。用 `torch._dynamo.explain(fn)(*args)` 能列出中断次数和原因；修法通常是把分支改成张量运算（`torch.where`）或把日志移出热路径。

本机（M1，torch 2.8，MPS 后端）实测，同一脚本第 2、3 节：

```
== 2. torch.compile on mps, torch 2.8.0
  首次调用（含编译）: 2.29 s
  max|compiled - eager| = 1.907e-06
  eager     27.858 ms  (按理想 2 次搬运算    4.8 GB/s)
  compiled   3.720 ms  (按理想 2 次搬运算   36.1 GB/s)

== 3. 图中断（graph break）：函数中间有 print / .item() 数据依赖分支
  f_break: graphs=3 graph_breaks=2
     reason: Failed to trace builtin operator
     reason: Unsupported Tensor.item() call with capture_scalar_outputs=False
  f_clean: graphs=1 graph_breaks=0
```

怎么读：`x: [4096, 4096]` FP32 是 64 MiB；compile 后 3.7 ms，按\"读一次写一次\"折算 36 GB/s，约为本机实测拷贝带宽（约 60 GB/s，[05 篇](05-gpu-performance-model.md)）的六成；eager 慢 7.5 倍，因为多个 kernel 各自读写整个张量。这台机器在测量时还有其他负载，绝对值会波动，比例更可信。首次调用的 2.3 秒是编译时间，生产里（例如 vLLM）在开始服务前完成编译。`f_break` 被 `print` 和 `.item()` 切成 3 段图；改成 `torch.where` 的 `f_clean` 只有 1 段。

### 注意力不靠 compile，靠专用 kernel

torch.compile 擅长把逐元素运算和归约融合起来，但不会自己\"发明\"在线 softmax。注意力直接调用 `scaled_dot_product_attention`，由它派发到 FlashAttention 等手写 kernel。需要改注意力分数（相对位置偏置、滑动窗口、文档掩码、软截断）又不想手写 kernel 时，用 PyTorch 的 [FlexAttention](https://pytorch.org/blog/flexattention/)：你写一个 `score_mod(score, b, h, q_idx, kv_idx)` 或掩码函数，torch.compile 把它下沉（lower）成一个融合的 FlashAttention 风格 kernel，不物化额外的 `[T, T]` 内存，反向自动生成，并能按块掩码跳过整块。它就是\"在线 softmax 循环 + 在 S 块上插入你的函数\"。

### 什么时候值得手写 kernel

从低到高的选择顺序：

1. **先用现成的**：cuBLAS/cuDNN、FlashAttention、FlashInfer，加 torch.compile 融合剩下的逐元素运算。大多数训练和推理代码到这一步就够了。
2. **Triton**：算子是\"逐行/逐块 + 归约\"的形状（归一化、softmax、融合的激活 + 量化、MoE 的分组 GEMM、新的注意力变体），现成 kernel 没覆盖。用 Python 写，开发和调参成本远低于 CUDA C++，同一份代码还能编译到 AMD GPU。
3. **CUTLASS / CuTe**：需要拿到最后的 10–30% 峰值，或要用 Hopper/Blackwell 新硬件特性（TMA、warp 专门化、Blackwell 的 Tensor Memory、2-CTA MMA）而 Triton 还没暴露时。CUTLASS 是 NVIDIA 的 C++ 模板库，CuTe 是其中描述张量布局和线程映射的核心抽象；CUTLASS 4.x 提供 Python 里的 [CuTe DSL](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/dsl_introduction.html)。FA2/FA3 用 C++ CUTLASS 写，FA4 用 CuTe DSL 写。
4. **ThunderKittens**（[arXiv 2410.20399](https://arxiv.org/abs/2410.20399)，ICLR 2025）：斯坦福 Hazy Research 的 C++ 内嵌框架，介于 Triton 和 CUTLASS 之间。按论文摘要：warp 级以 16×16 矩阵块为基本数据结构，块级提供重叠异步操作的模板，网格级帮助隐藏块启动开销；在 GEMM 和注意力推理上与 cuBLAS、FA3 持平，注意力反向比最强基线快 10–40%，线性注意力快 14 倍。适合研究新注意力/状态空间算子时想要接近手写 CUDA 的性能。

判断标准：先用 profiler（见 [17 性能分析与调试](17-profiling-debugging-eval.md)）确认这个算子在端到端时间里占比够大（例如 >10%），再按 roofline 算它离带宽或算力屋顶还差多少。差距小、占比小，就不值得写。

## 今天的生产 kernel：FA2 → FA3 → FA4 各改了什么

算法本身（分块 + 在线 softmax + 重算反向）从 2022 年起没变。之后每一代都是为了**让新硬件上的 kernel 接近矩阵乘法的峰值算力**，改的是工作划分和流水线。理解它们只需要一个事实：GPU 的矩阵乘法单元（Tensor Core）每代翻倍，而算指数、做逐元素运算的单元涨得慢。

表里会出现几个 GPU 术语（详见 [GPU 性能模型](05-gpu-performance-model.md)）：流式多处理器（Streaming Multiprocessor，SM）是 GPU 上独立调度的计算单元，A100 有 108 个、H100 SXM 有 132 个；线程束（warp）是 32 个同步执行的线程，warpgroup 是 4 个相邻 warp；线程块（thread block，NVIDIA 文档也叫 CTA，Cooperative Thread Array）是被分到一个 SM 上的一组 warp；MMA（Matrix Multiply-Accumulate）指 Tensor Core 上的一次块矩阵乘加；FMA（Fused Multiply-Add）是普通浮点单元上的乘加指令。

| 版本 | 硬件 | 瓶颈 | 改动 | 论文自述结果 |
|---|---|---|---|---|
| FlashAttention-2（2023） | A100 | 非矩阵乘法运算贵：A100 FP16 矩阵乘 312 TFLOPs/s，非矩阵乘 FP32 只有 19.5 TFLOPs/s（每个非矩阵乘 FLOP 贵 16 倍）；长序列时 batch×头数不够填满 108 个 SM | 只在最后除一次 $\ell$；反向只存 $\mathrm{lse}$；外层循环换成 Q 块并在序列维度上并行；warp 之间切分 Q 而不是 K，避免经共享内存做归约 | 比 FA1 约快 2 倍，A100 上达理论峰值 50–73% |
| FlashAttention-3（2024） | H100 SXM | H100 SXM FP16 矩阵乘 989 TFLOPs/s，指数等特殊函数只有 3.9 TFLOPs/s；head_dim 128 时指数运算时间可达矩阵乘的一半 | 生产者/消费者 warp 专门化（warp specialization）：生产者 warp 只用 TMA（Tensor Memory Accelerator，异步拷贝单元）搬数据，消费者 warp 只算；两个 warpgroup "乒乓"调度，一个做 softmax 时另一个做矩阵乘；FP8 用分块量化 + Hadamard 变换（incoherent processing）降误差 | FP16 达 740 TFLOPs/s（75% 利用率），FP8 接近 1.2 PFLOPs/s；FP8 误差比基线 FP8 注意力低 2.6 倍 |
| FlashAttention-4（2026） | B200/GB200 | B200 FP16/BF16 稠密矩阵乘约 2.25 PFLOPS（按 DGX B200 整机规格 ÷ 8 推算，见 [05 篇](05-gpu-performance-model.md)；H100 SXM 约 1 PFLOPS），共享内存带宽和指数单元基本没涨，论文分析指数和共享内存流量比矩阵乘多耗时 25–60% | 用 FMA 单元上的多项式近似软件模拟一部分指数；**条件重缩放**：kernel 用以 2 为底的指数 `exp2`，分数先乘 $\log_2 e$；只有最大值涨幅超过阈值 $\theta$（论文取 8，对应缩放因子 $2^8=256$）才更新 $m$ 并缩放 acc，否则继续用旧的 $m$；反向用 256 KB/SM 的 Tensor Memory 和 2-CTA MMA 减共享内存流量和原子加；全部用 Python 里的 CuTe-DSL 编写 | B200 BF16 达 1613 TFLOPs/s（71% 利用率），比 cuDNN 9.13 快至多 1.3 倍，比 Triton 快 2.7 倍；编译速度快 20–30 倍 |

FA4 的条件重缩放（论文 3.1.4 节）可以直接在本篇代码里验证（第 5 节）。代码和 FA4 一样先把分数乘 $\log_2 e$ 换到以 2 为底，再用 $2^{s-m}$ 代替 $e^{s-m}$，结果不变。为什么跳过重缩放仍然正确？因为 $\ell$ 和 acc 只要以**同一个**基准 $m'$ 累加，最后的比值 $\mathrm{acc}/\ell$ 和基准无关；不更新 $m$ 的唯一风险是 $2^{s-m'}$ 大于 1，阈值 $\theta=8$ 保证它不超过 $2^8=256$，FP32 累加器装得下。实测（随机数据，一行 4096 个分数，64 个块）：

```
always     : rescales=  4/64 blocks, max abs error=5.20e-17
conditional: rescales=  0/64 blocks, max abs error=5.55e-17
```

随机数据下最大值本来就很快稳定，只有 4 次重缩放；条件版本一次都不需要，误差一样。在 GPU 上，跳过的是整个 `[B_r, d_h]` 累加器的乘法和 warp 内的分支。

## 解码：Flash-Decoding（split-K）

推理的解码（decode）阶段每步每条序列只有 1 个新的查询 token（见 [推理：prefill、decode 与 KV 缓存](04-inference-kv-cache.md)），Q 是 `[1, d_h]`，K、V 是整个 KV 缓存 `[T, d_h]`。FlashAttention 按 batch × 头 × Q 块分配线程块，此时 Q 只有一块。Flash-Decoding 的博客（Dao et al., 2023）指出：batch 为 1 时 FlashAttention 用不到 GPU 的 1%（A100 有 108 个 SM）。

Flash-Decoding 增加了一个并行维度：**沿 KV 的序列长度切分**。

1. 把 K/V 切成若干段（只是视图，不拷贝）；
2. 每段独立跑一遍 FlashAttention（可以在不同 SM 上并行），输出这一段归一化后的部分结果 $o^{(s)}$ 和这一段的 logsumexp $\mathrm{lse}^{(s)}$；
3. 一个小的归约 kernel 用 $\mathrm{lse}^{(s)}$ 给各段加权：$w_s = e^{\mathrm{lse}^{(s)}} / \sum_t e^{\mathrm{lse}^{(t)}}$，$o = \sum_s w_s\, o^{(s)}$。

第 3 步就是在线 softmax 在"段"这一层又用了一次：$e^{\mathrm{lse}^{(s)}}$ 正是第 $s$ 段的 softmax 分母。代码第 6 节（T=32768，16 段）误差 3.12e-17。博客在 CodeLlama-34B 上测得长序列解码最多快 8 倍，注意力本身最多快 50 倍。这种切分在矩阵乘法里叫 split-K。

段数怎么选：[solutions/06_ex3_ex4.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/solutions/06_ex3_ex4.py) 把段数从 1 扫到 256（T=32768，d_h=128，float64），最大误差都在 2.4e-17 到 3.6e-17 之间：数学上段数不影响结果。GPU 上的取舍：段数 × batch × KV 头数要至少铺满 SM（H100 SXM 是 132 个）；但每段太短（例如 128 个 token）时，每个线程块的固定开销和最后的归约 kernel 占比变大。实际实现（FlashInfer、FA 的 split-KV）按 batch、头数和序列长度启发式选段数。

<div class="callout prod"><strong>生产中怎么做：</strong>
<ul>
<li><strong>训练</strong>：PyTorch 的 <code>scaled_dot_product_attention</code> 在 CUDA 上会派发到 FlashAttention 后端；Megatron 等训练框架在 Hopper 上用 FA3 或 cuDNN 的融合注意力，Blackwell 上用 FA4 / cuDNN。你几乎不会自己写前向反向。</li>
<li><strong>推理</strong>：vLLM V1 的注意力后端（attention backend）有 FlashAttention、FlashInfer 等，按硬件和模型选择；prefill 和 decode 在同一个批次里混合（见 07 篇 <a href="/llm-fundamentals/serving-systems/">推理服务系统</a>），kernel 同时处理"每条序列不同长度、KV 在分页块里"的情况，这需要 kernel 按块表（block table）间接寻址 K/V，而不是假设连续存储。Qwen4-35B-A3B 的部署分析记录 vLLM 用 FlashInfer kernel。</li>
<li><strong>新架构</strong>：稀疏注意力（DeepSeek-V4 的 CSA/HCA、Qwen 的 QSA）只对选中的块做注意力，块内仍是同样的在线 softmax，只是 K/V 块的下标来自索引器而不是连续的 j。DeepSeek-V4 技术报告（<a href="https://arxiv.org/abs/2606.19348">arXiv 2606.19348</a>）说明它们的稀疏注意力 kernel 与 KV 缓存布局协同设计（每块原始 token 数取压缩率 $m, m'$ 的最小公倍数的倍数），kernel 用 TileLang 编写。见 12 篇 <a href="/llm-fundamentals/sparse-attention/">稀疏注意力</a>。</li>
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

**练习 1：块大小与内存。**改 `memory_benchmark` 里的 `128, 128` 为 `32, 32` 和 `512, 512`。**预期（本机实测，±10%）：**分块版本峰值内存 32×32 时 T=1024→8192 为 0.30→2.07 MB，512×512 时为 4.39→6.17 MB，始终远小于朴素版本的 8.3→514 MB；32×32 时 T=8192 的 tiled 时间约 2 秒。

<details markdown="1"><summary>参考解答</summary>峰值 = 输出 O（T×64×4 字节，T=8192 时 2 MB）+ 一个块内同时存在的临时数组。512×512 时每个 `[512,512]` float32 临时数组 1 MB，`s`、`p`、`s - m` 和 `exp` 的中间结果同时存在约 4 个，所以多出约 4 MB；32×32 时临时数组只有 4 KB，峰值几乎全是 O。块越小 Python 循环次数越多（32×32 比 128×128 多 16 倍），numpy 下变慢；GPU 上块大小的约束是 SRAM 容量和 Tensor Core 的最小块形状。用 `check_forward` 换块大小，误差仍在 $10^{-7}$（float32）。</details>

**练习 2：FA1 循环顺序。**写一个外层 K/V、内层 Q 的版本，每次内层迭代都把 $m_i, \ell_i, O_i$（已归一化）读出、更新、写回 `[T]`/`[T,d_h]` 数组。**预期：**T=1000、d_h=64、块 64 时 float32 误差约 $4\times10^{-8}$（$<10^{-6}$ 即可）；O 块读写 512 次 = $2T_rT_c$，FA2 只写 $T_r=16$ 次。

<details markdown="1"><summary>参考解答</summary>代码 [solutions/06_ex2_fa1_order.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/solutions/06_ex2_fa1_order.py)，关键在 O 存的是归一化结果，更新前要先乘回旧 $\ell$：`o_new = (exp(m_old-m_new)*l_old*o_old + p@v_j) / l_new`。真实输出：

```
max|O_fa1 - O_naive| = 3.668e-08
O 块读+写次数 = 512 = 2 x T_r x T_c = 2 x 16 x 16; FA2 只写 T_r = 16 次
```

在 GPU 上，这 512 次是 HBM 读写；FA2 把 $m,\ell,$ acc 全程留在寄存器里，只在最后写 16 次。</details>

**练习 3：有意思的输入。**把条件重缩放实验的分数改成递增序列 `s = np.linspace(0, 200, n)`（log2 域，n=4096，块 64）。**预期（精确值）：**`always` 重缩放 63/63 次，`conditional` 21/63 次，误差约 $10^{-16}$。

<details markdown="1"><summary>参考解答</summary>代码 [solutions/06_ex3_ex4.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/solutions/06_ex3_ex4.py)。每块最大值涨 $200/4095\times64\approx3.13$；阈值 8，要累计 3 块（9.4 > 8）才触发一次，63 个块间隔约触发 21 次。真实输出：

```
ex3 always     : rescales=63/63, max abs error=9.71e-17
ex3 conditional: rescales=21/63, max abs error=9.71e-17
```
</details>

**练习 4：图中断。**在 [06_torch_compile_rmsnorm.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/06_torch_compile_rmsnorm.py) 的 `f_break` 里只删掉 `print`，保留 `.item()`。**预期：**`graph_breaks=1`、`graphs=2`。

<details markdown="1"><summary>参考解答</summary>剩下的中断原因是 `Unsupported Tensor.item() call with capture_scalar_outputs=False`。设置 `torch._dynamo.config.capture_scalar_outputs = True` 后 `.item()` 本身能进图，但 `if` 依赖它的值仍会中断（本机实测仍是 1 次中断，原因变为 `generic_jump SymNodeVariable()`）；彻底的修法是 `f_clean` 的 `torch.where`。</details>

## 自检：你现在应该能

- 算出 Qwen4-35B-A3B 一个注意力层在 32K 稠密 prefill 时 FP32 分数矩阵约 68.7 GB，并说出 FlashAttention 让它不出现在 HBM 的方法。
- 不看本文写出在线 softmax 的三行更新（$m_{new}$、$\alpha$、$\ell$、acc），并解释为什么只在最后除一次 $\ell$。
- 推出 $\Delta_i = do_i\cdot o_i$，说明反向只需保存 $O$ 和每行一个 $\mathrm{lse}_i$。
- 指出 Triton kernel 里 `program_id`、`BLOCK`、`mask`、`autotune` 各自负责什么，并用 `torch._dynamo.explain` 找出一个函数的图中断。
- 说出 FA2、FA3、FA4、Flash-Decoding 各自针对的硬件瓶颈。

## 延伸阅读

- Tri Dao et al. [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)（NeurIPS 2022），Algorithm 1、定理 2、附录 B 的反向。
- Tri Dao. [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)，第 3 节。
- Jay Shah et al. [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)。
- Ted Zadouri et al. [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](https://arxiv.org/abs/2603.05451)（MLSys 2026），3.1.3 节的指数模拟、3.1.4 节的条件重缩放。
- Tri Dao et al. [Flash-Decoding for long-context inference](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)（Stanford CRFM 博客）。
- Maxim Milakov, Natalia Gimelshein. [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)。
- Zihao Ye. [From Online Softmax to FlashAttention](https://courses.cs.washington.edu/courses/cse599m/23sp/notes/flashattn.pdf)（本篇讲解顺序的来源）。
- ThunderKittens：[arXiv 2410.20399](https://arxiv.org/abs/2410.20399)；CUTLASS [CuTe DSL 文档](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/dsl_introduction.html)；Triton 教程 [Fused Softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)、[Layer Normalization](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html)。
- Triton 教程 [Fused Attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)；PyTorch 博客 [FlexAttention](https://pytorch.org/blog/flexattention/)；[torch.compiler 文档](https://docs.pytorch.org/docs/stable/torch.compiler.html)。
