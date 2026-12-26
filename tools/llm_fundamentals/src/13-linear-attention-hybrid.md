---
title: 线性注意力与混合架构：DeltaNet、Gated DeltaNet、KDA
desc: 去掉 softmax 后注意力变成一个固定大小的状态矩阵；delta 规则让它能改写记忆；Qwen3.8-Flash-Next/Qwen4 和 Kimi Linear 为什么用 3:1 混合；serving 时状态怎么管。附可运行的等价性验证与关联回忆实验。
date: 2026/12/26
---

## 这一篇解决什么问题

[第 12 篇](12-sparse-attention.md)的稀疏注意力仍然要存下全部 KV、每步仍要给所有 token 打分。另一条路更激进：**让每一层只维护一个固定大小的状态矩阵**，不管上下文多长，decode 每步的计算和显存都是常数。这就是线性注意力（linear attention）。

2026 年它已经是生产主线的一半：Qwen3.8-Flash-Next 和 Qwen4-35B-A3B 的 3/4 层是 Gated DeltaNet（GDN），Kimi Linear 的 3/4 层是 Kimi Delta Attention（KDA），剩下 1/4 层用（稀疏的）全注意力。本篇讲清楚：

- 线性注意力怎么从 softmax 注意力推出来，状态矩阵 $S$ 是什么、形状多大；
- 为什么最朴素的线性注意力效果差（记忆只能加、不能改，key 一多就互相串扰）；
- 门控衰减、delta 规则、Gated DeltaNet、KDA 各自修了什么；
- 训练时为什么要用"分块并行"形式，DeltaNet 的分块形式怎么推；
- 为什么生产模型都保留 1/4 的全注意力层，以及 vLLM 怎么给这种混合模型管缓存。

读完你能自己写出线性注意力的三种等价形式、DeltaNet 的递推与分块（WY）形式并对拍到 1e-6，并用一个关联回忆实验量化"固定大小状态能记多少"。

**预计用时：** 全篇约 6 小时（阅读 3 + 动手 3）；两周核心路线只读其中一部分，见 [00 篇路线图](00-overview.md)。

前置：[第 2 篇](02-gpt-from-scratch.md)的注意力公式、[第 4 篇](04-inference-kv-cache.md)的 KV 缓存；"梯度下降""损失"不熟先读 [机器学习从零开始](01a-ml-basics.md)，本篇 delta 规则的推导会用到"对一个平方误差做一步梯度下降"。

讲解顺序参考了 Songlin Yang（GDN、DeltaNet 并行算法作者之一）的博客 [DeltaNet Explained Part I](https://sustcsonglin.github.io/blog/2024/deltanet-1/) 和 [Part II](https://sustcsonglin.github.io/blog/2024/deltanet-2/)：softmax 注意力 → 去 softmax 后用结合律得到状态 → 关联记忆的检索误差 → 门控 → delta 规则 → 分块并行。本篇把数学换成张量形状和可运行代码，最后接到 2026 年的生产模型。

## 从 softmax 注意力到一个 d×d 的状态

单头因果注意力，第 $t$ 个位置的输出（$T$ 为序列长度，$t \le T$；形状记号：$q_t, k_j, v_j \in \mathbb{R}^{d}$，$d$ 即头维度 $d_h$）：

$$
o_t = \sum_{j=1}^{t} \frac{\exp(q_t^\top k_j)}{\sum_{l \le t}\exp(q_t^\top k_l)}\, v_j
$$

要算 $o_t$，必须保留全部 $t$ 个 $k_j, v_j$——这就是 KV 缓存，大小随 $t$ 线性增长。

**去掉 softmax**（先不管归一化），只留内积：

$$
o_t = \sum_{j=1}^{t} v_j\,(k_j^\top q_t) = \Big(\sum_{j=1}^{t} v_j k_j^\top\Big)\, q_t
$$

第二步只是矩阵乘法的结合律：$v_j (k_j^\top q_t) = (v_j k_j^\top) q_t$。括号里的东西与 $q_t$ 无关，记为状态

$$
S_t = \sum_{j=1}^{t} v_j k_j^\top = S_{t-1} + v_t k_t^\top, \qquad o_t = S_t\, q_t
$$

- $v_t k_t^\top$：外积，形状 `[d_v, d_k]`（向量 `[d_v, 1]` 乘 `[1, d_k]`）；
- $S_t$：形状 `[d_v, d_k]`，**与序列长度无关**；
- decode 每步：一次外积加到 $S$ 上（写），一次矩阵乘向量（读），都是 $O(d^2)$。

此处沿用论文（DeltaNet、GDN、Songlin Yang 博客）的列向量写法：$q_t, k_t, v_t$ 是列向量，$S$ 为 `[d_v, d_k]`，读出写成 $S q_t$。换成本系列的行向量约定 $y = xW$，就是 $o_t = q_t S^\top$，$S^\top$ 为 `[d_k, d_v]`（即 W:[in,out]）。代码里的 `S @ q` 与论文一致。

所以线性注意力就是一个状态为矩阵的循环网络（RNN）。对比：softmax 注意力 decode 第 $t$ 步要读 $2td$ 个数；线性注意力永远读写 $d^2$ 个数。代码实测（$T=256, d=32$）：状态 1024 个数，同长度的 KV 缓存 16384 个数，而且后者随 $T$ 继续增长。

整段序列一起算时（训练、prefill），同一件事可以写成矩阵形式 $O = (QK^\top \odot M)V$（这里 $Q,K,V$ 是 `[T, d]`，每行一个 token，已是行向量形式），$M$ 是下三角因果掩码，形状 `[T, T]`。这是"并行形式"，$O(T^2 d)$，和 softmax 注意力一样，只是少了 softmax。

<figure>
<svg viewBox="0 0 720 200" width="100%" xmlns="http://www.w3.org/2000/svg" font-size="12">
<text x="10" y="20" font-size="14">softmax 注意力（decode）</text>
<g fill="#eaf2fb" stroke="#2980b9"><rect x="10" y="30" width="24" height="24"/><rect x="36" y="30" width="24" height="24"/><rect x="62" y="30" width="24" height="24"/><rect x="88" y="30" width="24" height="24"/><rect x="114" y="30" width="24" height="24"/><rect x="140" y="30" width="24" height="24"/></g>
<text x="175" y="47">… K、V 缓存：t 个 [d]，每步 +1，读全部</text>
<text x="10" y="90" font-size="14">线性注意力（decode）</text>
<rect x="10" y="100" width="80" height="80" fill="#fdf2e9" stroke="#d35400"/><text x="50" y="145" text-anchor="middle">S [d_v, d_k]</text>
<text x="110" y="120">写：S ← S + v_t k_tᵀ（外积）</text>
<text x="110" y="145">读：o_t = S q_t（矩阵 × 向量）</text>
<text x="110" y="170">大小固定 d²，与 t 无关；旧信息被"叠加"在同一个矩阵里</text>
</svg>
<figcaption>两种注意力在 decode 时维护的状态。线性注意力把全部历史压进一个 d_v×d_k 矩阵。</figcaption>
</figure>

### 三种形式算的是同一个东西

完整代码：[13_linear_attention.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/13_linear_attention.py)。核心是递推形式和分块形式：

```python
def linear_attention_recurrent(Q, K, V):          # Q, K, V: [T, d]
    S = torch.zeros(V.shape[1], K.shape[1])       # S: [d_v, d_k]
    out = []
    for t in range(T):
        S = S + torch.outer(V[t], K[t])           # 写：外积
        out.append(S @ Q[t])                      # 读：[d_v]
    return torch.stack(out)

def linear_attention_chunkwise(Q, K, V, C=16):
    S = torch.zeros(V.shape[1], K.shape[1])
    Mc = torch.tril(torch.ones(C, C))
    out = []
    for s in range(0, T, C):
        q, k, v = Q[s:s+C], K[s:s+C], V[s:s+C]    # 各 [C, d]
        inter = q @ S.T                           # 之前所有块经状态贡献 [C, d_v]
        intra = ((q @ k.T) * Mc) @ v              # 块内因果部分，矩阵乘 [C, d_v]
        out.append(inter + intra)
        S = S + v.T @ k                           # 整块一次写入状态
    return torch.cat(out)
```

真实输出（float64）：

```text
[形式等价] T=256, d=32: max|parallel-recurrent|=3.98e-13, max|parallel-chunkwise|=2.56e-13
```

三者差别只在舍入误差。

### 为什么训练要用分块形式

- **递推形式**：一个 token 一个 token 地循环，每步是 `[d] × [d]` 的小运算。GPU 的张量核（[第 5 篇](05-gpu-performance-model.md)）擅长大矩阵乘，这种逐步循环几乎用不上算力，训练时没法接受。
- **并行形式**：全是大矩阵乘，但 $O(T^2)$，失去了线性注意力的意义。
- **分块形式**：长度 $T$ 切成 $T/C$ 块。块内用并行形式（`[C, C]` 的矩阵乘，GPU 友好），块间只传递一次状态 $S$。总成本 $O(T C d + T d^2)$，串行步数从 $T$ 降到 $T/C$。这是 [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) 等库的训练 kernel 的基本结构。

对朴素线性注意力，块内是简单的矩阵乘；对 DeltaNet，状态更新依赖 $S$ 自己，块内要解一个下三角方程组——下文"DeltaNet 的分块形式"一节给出完整推导和代码。

## 朴素线性注意力为什么不够好：记忆只能叠加

把 $S = \sum_i v_i k_i^\top$ 当作一个键值存储。用某个已存的 key $k_j$（单位长度）去查：

$$
S k_j = \sum_i v_i\,(k_i^\top k_j) = v_j + \underbrace{\sum_{i \ne j} (k_i^\top k_j)\, v_i}_{\text{检索误差}}
$$

只有所有 key 两两正交时误差才为 0。$d$ 维空间里最多 $d$ 个正交向量，所以**存的对数超过 $d$ 时必然串扰**（GDN 论文称之为"记忆碰撞"，memory collision）。而且 $S$ 只会累加：同一个 key 绑定了新的 value，旧 value 也还在里面，读出来是新旧混合。

（真正的线性注意力还会对 $q, k$ 套一个特征映射并加归一化分母，以模仿 softmax 的正性；这不改变上面"固定容量、只能叠加"的结论，所以本篇略过。）

## 修法一：门控衰减

最直接的修法是每步先把旧状态乘一个衰减系数：

$$
S_t = \alpha_t\, S_{t-1} + v_t k_t^\top, \qquad \alpha_t \in (0, 1)
$$

$\alpha_t$ 由当前输入算出（数据相关）。Mamba-2 就是这种"每个头一个标量"的门控（GDN 论文第 2 节）。它解决了"无限累积"，但问题是**一刀切**：想忘掉某一条关联时，所有关联都按同样比例衰减。

## 修法二：delta 规则（DeltaNet）

DeltaNet 的更新：

$$
S_t = S_{t-1} - \beta_t\,(S_{t-1} k_t - v_t)\, k_t^\top
$$

- $S_{t-1} k_t$：用当前 key 从记忆里读出"旧值"，形状 `[d_v]`；
- $S_{t-1}k_t - v_t$：旧值和新值的差，也就是预测误差；
- $\beta_t \in (0,1)$：写入强度，由输入算出；
- 再乘 $k_t^\top$：只在 $k_t$ 这个方向上修正。

两种看法：

1. **擦除 + 写入**：令 $v^{\text{old}} = S_{t-1}k_t$，上式等于 $S_t = S_{t-1} - v^{\text{old}}k_t^\top + \big((1-\beta_t)v^{\text{old}} + \beta_t v_t\big)k_t^\top$。$\beta_t=1$ 时就是把 $k_t$ 对应的旧值整个替换成新值。
2. **在线回归**：把 $S$ 当作一个线性模型的参数，目标是让 $S k_t \approx v_t$。对平方误差 $\tfrac12\lVert S k_t - v_t\rVert^2$ 求梯度是 $(S k_t - v_t)k_t^\top$（对矩阵求梯度的规则：$\partial \tfrac12\lVert Sk-v\rVert^2/\partial S = (Sk-v)k^\top$，形状和 $S$ 一样 `[d_v, d_k]`；推导见 [第 1 篇「对矩阵求梯度」一节](01-linear-algebra-refresher.md)），学习率取 $\beta_t$ 做一步梯度下降，就得到上式。朴素线性注意力对应的是一个线性损失 $-\langle S k_t, v_t\rangle$ 的梯度步，它不看"已经存了什么"，只管往上加。

代码：

```python
def deltanet_recurrent(Q, K, V, beta, alpha=None):
    S = torch.zeros(V.shape[1], K.shape[1])            # [d_v, d_k]
    out = []
    for t in range(T):
        if alpha is not None:                          # Gated DeltaNet：先整体衰减
            S = alpha[t] * S
        pred = S @ K[t]                                # 记忆对 k_t 的当前读数 [d_v]
        S = S - beta[t] * torch.outer(pred - V[t], K[t])
        out.append(S @ Q[t])
    return torch.stack(out)
```

### DeltaNet 的分块形式：从递推到 WY 表示

训练时要用分块形式，但 DeltaNet 的更新里 $S_{t-1}$ 出现在误差项 $S_{t-1}k_t$ 里，不能像朴素线性注意力那样"整块 $V^\top K$ 一次加进去"。下面按 Songlin Yang 的 [Part II](https://sustcsonglin.github.io/blog/2024/deltanet-2/) 和论文 [arXiv 2406.06484](https://arxiv.org/abs/2406.06484)（Parallelizing Linear Transformers with the Delta Rule over Sequence Length）推一遍。记号仍是列向量，$S$ 为 `[d_v, d_k]`，$k_t$ 已做 L2 归一化。

**第 1 步：写成"乘一个转移矩阵 + 加一项"。** 展开更新：

$$
S_t = S_{t-1}\,(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top
$$

$I - \beta_t k_t k_t^\top$ 是 `[d_k, d_k]` 的"单位阵减秩 1"。把它连乘 $C$ 次再存下来是 $O(C d^3)$ 的稠密乘法，不可接受。

**第 2 步：块内的状态只是"外积之和"。** 取一块（块内位置 $r = 1..C$，块起点状态记为 $S_0$）。归纳可证（博客 Part II 给了证明），块内任一位置的状态都能写成

$$
S_r = S_0 \Big(I - \sum_{i=1}^{r} w_i k_i^\top\Big) + \sum_{i=1}^{r} u_i k_i^\top
$$

其中 $w_i \in \mathbb{R}^{d_k}$、$u_i \in \mathbb{R}^{d_v}$ 满足

$$
w_r = \beta_r\Big(k_r - \sum_{i<r} w_i\,(k_i^\top k_r)\Big),\qquad
u_r = \beta_r\Big(v_r - \sum_{i<r} u_i\,(k_i^\top k_r)\Big)
$$

这就是 WY 表示：连乘的 Householder 式矩阵 $\prod (I-\beta k k^\top)$ 被压成 $I - W^\top K$，只需存 $C$ 个向量。

**第 3 步：把递推变成一次三角求逆。** 把 $w_r$ 的式子按行堆起来（$W, K$ 都是 `[C, d_k]`，每行一个位置）：$W = \mathrm{diag}(\beta)K - \mathrm{tril}(\mathrm{diag}(\beta) K K^\top, -1)\,W$，即

$$
\big(I + A\big)\,W = \mathrm{diag}(\beta) K,\qquad A = \mathrm{tril}\big(\mathrm{diag}(\beta)\,K K^\top,\,-1\big)\ \ [C, C]
$$

$$
W = (I+A)^{-1}\mathrm{diag}(\beta)K\ \ [C, d_k],\qquad U = (I+A)^{-1}\mathrm{diag}(\beta)V\ \ [C, d_v]
$$

$A$ 严格下三角（$\mathrm{tril}(\cdot,-1)$ 只留对角线以下），所以 $I + A$ 是对角为 1 的下三角阵，求逆用前代即可（博客称之为 UT 变换；博客写作 $T=(I-A')^{-1}$（博客的 $T$ 是矩阵，与本系列表示序列长度的 $T$ 无关）、$A'=\mathrm{tril}(-\mathrm{diag}(\beta)KK^\top,-1)$，与这里只差一个符号约定）。这一步是 $O(C^2 d + C^3)$，全是小矩阵运算。

**第 4 步：块输出和块末状态。** 令 $U' = U - W S_0^\top$（`[C, d_v]`，"新值减去旧状态已经能预测的部分"），则

$$
O = Q S_0^\top + \big(QK^\top \odot M\big)\,U' \ \ [C, d_v],\qquad S_{\text{next}} = S_0 + U'^\top K \ \ [d_v, d_k]
$$

$M$ 是含对角线的下三角掩码。和朴素线性注意力的分块形式逐项对比：只是把 $V$ 换成了 $U'$。所以 DeltaNet 的训练 kernel = "块内三角求逆造 $U', W$" + "和线性注意力一样的矩阵乘"。

```python
def deltanet_chunkwise(Q, K, V, beta, C=16):      # Q,K,V: [T, d]; beta: [T]
    S = torch.zeros(V.shape[1], K.shape[1])        # [d_v, d_k]
    out = []
    for s0 in range(0, T, C):
        q, k, v, b = Q[s0:s0+C], K[s0:s0+C], V[s0:s0+C], beta[s0:s0+C]
        c = len(q)
        A = torch.tril((b[:, None] * k) @ k.T, -1)                 # [c, c] 严格下三角
        Tm = torch.linalg.solve_triangular(torch.eye(c) + A, torch.eye(c), upper=False)
        W = Tm @ (b[:, None] * k)                                  # [c, d_k]
        U = Tm @ (b[:, None] * v)                                  # [c, d_v]
        Up = U - W @ S.T                                           # [c, d_v]
        out.append(q @ S.T + ((q @ k.T) * torch.tril(torch.ones(c, c))) @ Up)
        S = S + Up.T @ k                                           # [d_v, d_k]
    return torch.cat(out)
```

和逐 token 递推 `deltanet_recurrent` 对拍（$T=256$、$d=32$、$C=16$、$\beta\sim U(0,1)$、key 单位长度），真实输出：

```text
[DeltaNet 分块=递推] float64, T=256, d=32, C=16: max|chunk-rec|=8.88e-15, max|o|=15.71
[DeltaNet 分块=递推] float32, T=256, d=32, C=16: max|chunk-rec|=4.77e-06, max|o|=16.03
```

float64 下只差舍入，float32 下约 $5\times10^{-6}$（输出量级 16，相对误差约 $3\times10^{-7}$）。Gated DeltaNet 论文和 Kimi Linear 报告分别给出了带衰减的分块算法（在此基础上加入累积衰减因子，本篇不展开）；Part II 的 Triton 实现在 [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)。

## 修法三：两个一起——Gated DeltaNet

GDN 论文（[arXiv 2412.06464](https://arxiv.org/abs/2412.06464)）观察到门控和 delta 规则互补：门控能**快速清空**记忆，delta 规则能**精确改写**某一条。合起来：

$$
S_t = \alpha_t S_{t-1} - \beta_t\,(\alpha_t S_{t-1} k_t - v_t)\, k_t^\top
$$

也就是先把旧状态整体乘 $\alpha_t$，再对衰减后的状态做一次 delta 更新（与上面代码里 `alpha` 分支一致）。$\alpha_t \to 0$ 时清空记忆，$\alpha_t \to 1$ 时退化为纯 DeltaNet。

论文报告 GDN 在语言建模、常识推理、上下文检索、长度外推和长上下文理解上都超过 Mamba2 和 DeltaNet。

## 修法四：更细的门——KDA（Kimi Linear）

Kimi Linear 技术报告（[arXiv 2510.26692](https://arxiv.org/abs/2510.26692)）的 Kimi Delta Attention（KDA）在 GDN 上把门控从"每头一个标量"改成**每个通道一个衰减率**：$\alpha_t$ 从标量变成向量，作用为 $\mathrm{Diag}(\alpha_t)$，每个特征维度有自己独立的遗忘速度（报告说这类似 GLA 的做法）。报告的解释是：不同维度以不同速率衰减，等于让状态的不同维度负责不同时间尺度的信息；GDN 的每头标量衰减没有这种维度间的多样性。

工程上，报告把 KDA 的状态转移写成一种特化的"对角加低秩"（Diagonal-Plus-Low-Rank，DPLR）矩阵，并写了专门的分块并行算法，称计算量比通用 DPLR 形式少很多，同时与经典 delta 规则保持一致。

## 实验：固定大小的状态能记住多少对

关联回忆（associative recall）：存入 $n$ 对随机的 (key, value)，key 归一化到单位长度，$d=64$（状态 64×64）；然后用每个 key 去查，比较读出与正确 value 的余弦相似度（1 = 完全取回）。softmax 注意力保留全部 KV（用一个较尖的温度），作为参照。20 次随机试验平均：

```text
[关联回忆] key/value 维度 d=64（状态矩阵 64x64），20 次随机试验，读出与正确 value 的平均余弦相似度
  n 对 | softmax 注意力 | 线性注意力 | DeltaNet（β=1） | DeltaNet（β=1，过 3 遍）
    4 | 1.000 | 0.980 | 0.988 | 1.000
    8 | 1.000 | 0.954 | 0.972 | 1.000
   16 | 1.000 | 0.905 | 0.931 | 0.998
   32 | 1.000 | 0.821 | 0.839 | 0.976
   48 | 1.000 | 0.759 | 0.752 | 0.913
   64 | 1.000 | 0.710 | 0.671 | 0.818
   96 | 1.000 | 0.636 | 0.544 | 0.632
  128 | 1.000 | 0.578 | 0.445 | 0.489
  256 | 1.000 | 0.446 | 0.245 | 0.248

[覆盖写] 同一组 32 个 key 先绑旧值再绑新值：
  线性注意力  读出与新值余弦=0.578，与旧值余弦=0.594
  DeltaNet    读出与新值余弦=0.815，与旧值余弦=0.106
  n=128>d：线性注意力 最早 32 对余弦=0.594，最近 32 对余弦=0.580
  n=128>d：DeltaNet 最早 32 对余弦=0.227，最近 32 对余弦=0.775
```

<figure><img src="/llm-fundamentals/assets/13-assoc-recall.png" alt="关联回忆实验：余弦相似度随存储对数变化" style="max-width:100%"><figcaption>横轴存储对数 n（对数轴），虚线是 n = d = 64。softmax 注意力保留全部 KV，始终为 1；两种固定状态方法都在 n 接近 d 后明显下降。</figcaption></figure>

怎么读：

1. **固定状态的容量上限是真的**。$n$ 超过 $d$ 后，线性注意力和 DeltaNet 都掉得很明显；softmax 注意力因为存了全部 KV，一直是 1。这就是生产模型保留全注意力层的直接原因。
2. **$n<d$ 时 DeltaNet 能逼近精确**：过 3 遍（相当于对回归问题多做几步梯度下降）在 $n=16$ 时达到 0.998，而线性注意力是 0.905——线性注意力的串扰误差不会因为"再写一遍"而消失。
3. **改写**：同一 key 绑定新值后，线性注意力读出来新旧各一半（0.578 / 0.594）；DeltaNet 读出的是新值（0.815，旧值只剩 0.106）。
4. **$n>d$ 时 DeltaNet 的平均分比线性注意力还低，但它记住的是最近的**：最近 32 对 0.775，最早 32 对 0.227；线性注意力对新旧一视同仁地模糊（约 0.58–0.59）。语言建模里"最近的、被改写过的信息更重要"，这是 delta 规则在真实任务上占优的原因之一；门控（GDN、KDA）再让模型自己决定何时清空。

这个实验里 key 是随机的、$\beta$ 固定为 1、没有训练；真实模型的 $k, v, \beta, \alpha$ 都由网络学出来，数字不能直接外推，但"容量 ≈ 维度、delta 规则能改写、门控能清空"这三个结论和 Songlin Yang 博客引用的 MQAR、MAD 合成任务结果方向一致。

## 交互图：状态矩阵怎么一步步变

同一串写入（4 个不同的 key，其中 key0 被反复改写为新值）分别进入线性注意力和 DeltaNet。蓝色为正、红色为负；下方柱状图比较用刚写入的 key 读出的向量（蓝）和正确 value（灰）。拖 β 看写入强度的影响。

试一试：把 β 调到 1，预测 key0 第二次写入后 DeltaNet 读出的柱状图是否与新 value 完全重合（预期重合，因为 β=1 时旧值被整个替换；线性注意力则是新旧相加），再看图核对；然后把 β 调到 0.5，预期 DeltaNet 读出正好是"写入前的读数"和新 value 的平均（$S k = (1-\beta)S_{\text{old}}k + \beta v$）。

<div class="viz" id="state-update"></div>
<script src="/llm-fundamentals/assets/13-state-update.js"></script>

## 为什么生产模型都是混合架构

单靠线性层不够，这一点几家的报告说法一致：

- Kimi Linear 报告："长上下文检索仍是纯线性注意力的主要瓶颈"，所以和少量全局注意力层（MLA）混合；纯线性结构受有限状态容量限制，长序列建模和上下文检索在理论上就困难。
- Qwen3.8-Flash-Next 报告：GDN 层以线性代价把前缀压进固定状态，每 4 层一个全注意力层"保留直接的 token 级检索，这是任何有限状态记忆都无法精确复现的"。

具体配置：

| 模型 | 线性层 | 全局层 | 比例 | 说明 |
|---|---|---|---|---|
| Kimi Linear（48B 总 / 3B 激活） | KDA | MLA，不加位置编码（NoPE） | 3:1 | 报告：KV 缓存最多减 75%，1M 上下文解码吞吐最高 6 倍；位置信息完全由 KDA 层负责 |
| Qwen3.8-Flash-Next | Gated DeltaNet | 全注意力 → 继续预训练时换成 QSA | 3:1 | QSA 见 [第 12 篇](12-sparse-attention.md) |
| Qwen4-35B-A3B | Gated DeltaNet | QSA | 3:1 | 部署分析论文：3/4 层只有固定大小递推状态 |

Kimi 报告比较过逐层交替和逐头混合两种方式，选了逐层（报告称在简单性和训练稳定性上更好），3:1 是他们实验里质量-吞吐权衡最好的比例。

Kimi Linear 的 MLA 层完全不用位置编码，把"位置和近因偏好"全部交给 KDA——带衰减的递推天然知道"谁更近"。所以在混合架构里，线性层不只是"便宜的注意力"，还承担了位置编码的角色（RoPE 见 [第 10 篇](10-positional-encoding-long-context.md)）。

## serving 时的变化

线性层和全注意力层要的缓存完全不同：

- **全注意力层**：KV 缓存，按 token 增长，用 PagedAttention 分页（[第 7 篇](07-serving-systems.md)）。
- **线性层**：每个请求每层一个固定大小的状态（GDN 每头 $d_v \times d_k$ 个数，外加短卷积的少量状态），不随长度增长，**不需要按 token 分页**。对 Qwen4 这类 3:1 模型，部署分析论文的结论是：并发上限由内存（线性层每序列固定的递推状态 + 全注意力层按 token 增长的 KV，二者之和）或推理引擎的准入限制决定，具体取决于引擎和提示长度——许多短请求主要受状态内存限制，少数长请求主要受 KV 内存限制；长上下文相对全注意力模型很便宜，单请求 decode 速度在 256K 提示以内几乎不随提示长度变。

难点在**前缀缓存**。KV 缓存可以按块复用：两个请求前 1000 个 token 相同，就共享这 1000 个 token 的 KV 块。线性层的状态是"读完整个前缀之后的一个矩阵"，不能截一半复用——除非你恰好在那个位置存过一份状态快照。vLLM 的 [Hybrid KV Cache Manager 设计文档](https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/) 的做法：

- 所有层类型共用一个内存池，页大小必须统一；Mamba 类状态每层比一个 token 的 KV 大得多，所以**把注意力层的 block_size 调大**直到一页注意力 KV ≥ 一份状态，再把状态填充到这个大小（文档说这可能让注意力层 block_size 超过 400）。
- 前缀缓存：**在块边界缓存一份状态快照**；命中长度取全注意力组与状态组的交集。目前协调器只支持"全注意力 + 一种高效层"这两组。
- 多轮对话会累积很多旧快照，vLLM 默认把两轮以前的快照放到较低优先级、先于正常缓存块被驱逐。

投机解码也受影响：验证失败时 KV 缓存只需截断，递推状态却要回滚到某个检查点；部署分析论文专门指出这一点。

<div class="callout prod"><strong>生产中怎么做：</strong>2026 年主流长上下文开源模型的"线性层"是 Gated DeltaNet（Qwen3.8-Flash-Next、Qwen4-35B-A3B）或其细粒度门控变体 KDA（Kimi Linear），都以 3:1 与全局层混合，全局层用 MLA（Kimi）或稀疏的 QSA（Qwen）。训练用分块并行 kernel（flash-linear-attention 一类库）。服务侧，vLLM 用统一页大小的内存池同时存 KV 块和递推状态，前缀缓存靠在块边界存状态快照；Qwen4 部署分析论文在单张 H100 NVL 上测了 vLLM、SGLang、TokenSpeed、llama.cpp，报告前缀缓存在共享前缀负载、64 并发时把吞吐提升 2.5 倍，vLLM + MTP 单用户最快（对话负载 355 token/s）。</div>

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>用 flash-linear-attention 库里的 Gated DeltaNet 分块 kernel 和本篇 Python 递推对拍；在 vLLM 上跑 Qwen4-35B-A3B，开关前缀缓存，用多轮对话负载观察状态快照的命中率与显存占用。</div>

## 读论文时怎么定位

一篇新的线性注意力/循环层论文，通常在改下面某一处：

1. **状态更新规则**：加法（线性注意力）、门控衰减（Mamba-2 类）、delta 规则、门控 + delta（GDN）、更细的门（KDA）、更一般的转移矩阵（DPLR）。问：它能"擦除特定一条"吗？衰减是每头、每通道还是更细？
2. **能否分块并行训练**：有没有给出分块算法和 kernel？只给递推形式、只在小模型上跑，离生产很远。
3. **混合方式**：逐层还是逐头？比例多少？全局层是什么（完整、MLA、稀疏）？
4. **评估**：只看语言建模困惑度不够——一定要看上下文检索类任务（RULER、needle、MQAR 类合成任务），这是线性层的短板所在。
5. **serving 代价**：状态多大？前缀缓存和投机解码回滚怎么处理？有没有在 vLLM/SGLang 里实现？

当前生产形态是"大部分层线性 + 少量全局层"，所以一篇纯线性架构论文若声称能替代 Transformer，先看它在长上下文检索上和 3:1 混合基线比怎么样。

## 动手练习

在临时目录里运行（脚本把图写到 `./out/`）。

**练习 1：加门控。** `python 13_linear_attention.py --alpha 0.9`，看覆盖写实验多出的一行。**预期：**（本机实测，±0.001）Gated DeltaNet（α=0.9）读出与新值余弦 0.522、与旧值余弦 0.008；对照不加门控的 DeltaNet 0.815 / 0.106。

<details markdown="1"><summary>参考解答</summary>

```text
  DeltaNet    读出与新值余弦=0.815，与旧值余弦=0.106
  Gated DeltaNet（α=0.9） 读出与新值余弦=0.522，与旧值余弦=0.008
```

旧值几乎被清干净（0.106 → 0.008），但新值也从 0.815 掉到 0.522：64 次写入里，早写的新值被后面的写入衰减了 $0.9^{\text{后续步数}}$ 倍（最早写的新值要乘 $0.9^{31}\approx 0.04$）。这就是常数门控"一刀切"的代价；真实 GDN 的 $\alpha_t$ 由输入算出，模型只在需要清空时让它接近 0。
</details>

**练习 2：改维度。** `python 13_linear_attention.py --dim 128`。**预期：**（实测）线性注意力在 $n=64$ 时 0.819、$n=128$ 时 0.710——正好等于 $d=64$ 时 $n=32$（0.821）和 $n=64$（0.710）的值；DeltaNet（β=1）$n=128$ 时 0.676（$d=64$、$n=64$ 时 0.671）。即曲线整体右移一倍：容量随维度线性增长。

<details markdown="1"><summary>参考解答</summary>

实测表（$d=128$）节选：

```text
  n 对 | softmax 注意力 | 线性注意力 | DeltaNet（β=1） | DeltaNet（β=1，过 3 遍）
32 | 1.000 | 0.897 | 0.928 | 0.998
64 | 1.000 | 0.819 | 0.841 | 0.976
  128 | 1.000 | 0.710 | 0.676 | 0.824
  256 | 1.000 | 0.577 | 0.446 | 0.492
```

随机单位向量的串扰项方差约为 $(n-1)/d$，所以余弦只依赖 $n/d$：把 $d$ 和 $n$ 同时翻倍，数字几乎不变。这给了一个粗略的工程直觉：GDN 每头 $d_k=128$ 的状态，在不训练、随机 key 的条件下，能较好区分的关联数是几十条量级，比 128K 上下文少几个数量级——这就是混合架构要保留全注意力层的原因。
</details>

**练习 3：分块大小与串行步数。** 运行 [solutions/13_ex3.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/solutions/13_ex3.py)（float32，$T=1024$、$d=64$），比较 $C=1,16,64,256$。**预期：**所有 $C$ 的 max|chunk−rec| 都在 $10^{-5}$ 量级（实测 7.63e-06、1.05e-05、1.17e-05、2.15e-05），串行步数 1024/64/16/4；CPU 耗时随 $C$ 变大而下降（实测约 36、6、2–3、2 ms，具体毫秒数随机器负载波动）。

<details markdown="1"><summary>参考解答</summary>

```text
递推（逐 token）: 10 ms
C=   1: 串行步数  1024, max|chunk-rec| = 7.63e-06, 36 ms
C=  16: 串行步数    64, max|chunk-rec| = 1.05e-05, 6 ms
C=  64: 串行步数    16, max|chunk-rec| = 1.17e-05, 3 ms
C= 256: 串行步数     4, max|chunk-rec| = 2.15e-05, 2 ms
```

误差随 $C$ 略增：块越大，三角求逆和块内矩阵乘的累加越长，float32 舍入越多，但都远小于输出量级。$C=1$ 退化为"每块一个 token"，反而比纯递推慢（每步多了建 $A$、求逆的开销）。GPU 上 $C$ 还受 SRAM 容量限制（$[C,C]$ 和 $[C,d]$ 的块要放进共享内存），且块内 $O(C^2 d)$ 计算随 $C$ 增长，所以不是越大越好；Part II 提到 $C$ 取 16 的倍数才能用上张量核。
</details>

**练习 4：算状态大小。** 一个 GDN 层 16 个头、$d_k = d_v = 128$、BF16；同层若是 8 个 KV 头、$d_h=128$ 的全注意力，128K 上下文。**预期：**状态 $16\times128\times128\times2 = 524{,}288$ 字节 = 0.5 MiB；KV $131072\times2\times8\times128\times2 = 536{,}870{,}912$ 字节 = 512 MiB；比值 1024。

<details markdown="1"><summary>参考解答</summary>

KV 按通用公式（[第 4 篇](04-inference-kv-cache.md)）：每 token 每层 $2\times H_{kv}\times d_h\times b = 2\times8\times128\times2 = 4096$ 字节，乘 131072 个 token = 512 MiB。状态与长度无关，16 个头各一个 $128\times128$ 矩阵 = 0.5 MiB（短卷积状态另计，几 KB 量级）。比值 $= 512/0.5 = 1024$，即 $T\cdot 2H_{kv}/(H\cdot d_k) = 131072\times16/(16\times128)$。
</details>

## 自检：你现在应该能

- 写出线性注意力的递推 $S_t = S_{t-1} + v_t k_t^\top$、$o_t = S_t q_t$，并标出每个量在列向量和行向量两种约定下的形状；
- 从"对 $\tfrac12\lVert Sk_t-v_t\rVert^2$ 做一步梯度下降"推出 delta 规则，并说出 $\beta=1$ 时读出为什么正好是新 value；
- 写出 DeltaNet 分块形式里 $A$、$W$、$U$、$U'$、$O$、$S_{\text{next}}$ 的公式和形状，并解释为什么 $(I+A)$ 只需前代求逆；
- 用关联回忆实验的数字说明"固定状态容量 ≈ 维度"，以及门控、delta 规则各自修了什么；
- 说清 vLLM 怎么给 GDN 状态做前缀缓存（块边界快照），以及投机解码验证失败时递推状态为什么要回滚。

## 延伸阅读

- Songlin Yang，[DeltaNet Explained Part I](https://sustcsonglin.github.io/blog/2024/deltanet-1/)、[Part II](https://sustcsonglin.github.io/blog/2024/deltanet-2/)（本篇的讲解顺序和分块推导来源）
- Yang et al., Parallelizing Linear Transformers with the Delta Rule over Sequence Length：[arXiv 2406.06484](https://arxiv.org/abs/2406.06484)
- Gated DeltaNet：[arXiv 2412.06464](https://arxiv.org/abs/2412.06464)
- Kimi Linear（KDA）：[arXiv 2510.26692](https://arxiv.org/abs/2510.26692)
- Qwen3.8-Flash-Next 架构报告：[arXiv 2608.30320](https://arxiv.org/abs/2608.30320)
- Qwen4-35B-A3B 单卡 H100 部署分析：[arXiv 2612.17856](https://arxiv.org/abs/2612.17856)
- vLLM，[Hybrid KV Cache Manager](https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/)
- flash-linear-attention 库：[fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)

下一篇：[怎么读一篇新论文](14-reading-papers.md)。
