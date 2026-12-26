---
title: 线性代数速回：只复习用得到的部分
desc: 向量、点积、矩阵乘法、形状与广播、einsum、softmax、指数与对数、导数与梯度、FLOPs 计数、低秩分解——每一项都对应后面某篇文章里的具体计算。
date: 2026/12/26
---

## 这一篇解决什么问题

后面所有文章里的计算，拆到底只有几种操作：一批向量两两做点积、矩阵乘法、softmax、求导。这一篇把它们复习到"能看懂形状、能手算一个小例子、能估算计算量"的程度，其余线性代数（行列式、特征值、逆矩阵）一概不讲，因为后面用不到。

这一篇只讲数学和 numpy/PyTorch 写法，不涉及机器学习。"模型""训练"这些概念放在下一篇 [机器学习从零开始](01a-ml-basics.md)。

读完你能：

- 看到 `[B, H, T, d] @ [B, H, d, T]` 就说出结果形状，并知道每个元素是哪两个向量的点积；
- 写出数值稳定的 softmax，说明温度怎么改变分布；
- 用链式法则手算一个小函数的梯度，并和 PyTorch 自动求导对上；
- 估算一次矩阵乘法的浮点运算次数（FLOPs）；
- 说明为什么"把一个大矩阵拆成两个瘦矩阵的乘积"能省参数。

预计用时：约 6 小时（阅读 3 小时，跑代码和练习 3 小时）。

讲解顺序参考了 3Blue1Brown 的 [Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra)：先给数值定义，再给几何意义（点积 = 投影长度 × 长度，见其 [第 9 章](https://www.3blue1brown.com/lessons/dot-products)；矩阵 = 把基向量送到哪里，见其 [第 3 章](https://www.3blue1brown.com/lessons/linear-transformations)）。如果某一节读不懂，先看对应视频再回来。

完整代码：[01_linear_algebra.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/01_linear_algebra.py)。下文所有输出都是在 Apple Silicon Mac 上运行它的真实结果。

## 1. 向量与点积

**向量**就是一个定长的数字列表，例如 $a = [1, 2, 3]$。在 LLM 里，每个 token 在每一层都由一个向量表示，长度是隐藏维度（Qwen4-35B-A3B 是 2048）。

**点积（dot product）**：两个等长向量对应位置相乘再求和。

$$a \cdot b = \sum_{i=1}^{d} a_i b_i$$

$a, b$ 都是长度 $d$ 的向量，结果是一个数。

几何意义：$a \cdot b = |a|\,|b| \cos\theta$，$|a|$ 是长度（各分量平方和开根号），$\theta$ 是夹角。等价地，它是"$b$ 在 $a$ 方向上的投影长度"乘以 $|a|$。所以：

- 方向相近，点积为正且大；垂直，点积为 0；方向相反，为负。
- 两个向量都很长时，点积也会很大——这就是为什么注意力里要除以 $\sqrt{d}$（见 [第 2 篇](02-gpt-from-scratch.md)）。

除以两者长度后得到余弦相似度（cosine similarity）$\cos\theta$，只看方向，范围 $[-1, 1]$。

<div class="viz" id="viz-01-dot"></div>

```python
a = np.array([1.0, 2.0, 3.0]); b = np.array([2.0, 0.0, 1.0])
dot = a @ b                                            # 1*2 + 2*0 + 3*1
cos = dot / (np.linalg.norm(a) * np.linalg.norm(b))
```

```
a·b = 5.0  cos = 0.5976  夹角(度) = 53.3
```

**后面在哪里用**：注意力里，"当前 token 的 query 向量"和"每个历史 token 的 key 向量"做点积，得到"该看谁"的分数。稀疏注意力（[第 12 篇](12-sparse-attention.md)）里，用点积的上界或近似值提前判断哪些 key 块不值得读。

## 2. 矩阵乘法：一批点积，也是一个线性映射

**矩阵**是二维数组，形状 `[m, k]` 表示 m 行 k 列。矩阵乘法 $Y = XW$ 要求 $X$ 的列数等于 $W$ 的行数：

$$Y_{ij} = \sum_{p=1}^{k} X_{ip} W_{pj}$$

$X$ 形状 `[m, k]`，$W$ 形状 `[k, n]`，$Y$ 形状 `[m, n]`。

两种看法，后面都会用到：

**看法一：一批点积。** $Y_{ij}$ 就是 $X$ 的第 $i$ 行和 $W$ 的第 $j$ 列的点积。若 $X$ 是 m 个 token 的向量、$W$ 的每一列是一个"探测方向"，$Y$ 就是"每个 token 在每个方向上的得分"。

**看法二：线性映射。** 把 $W$ 当成一个函数：输入长度 $k$ 的行向量，输出长度 $n$ 的行向量。$W$ 的第 $p$ 行就是第 $p$ 个基向量 $[0,\dots,1,\dots,0]$ 被送到的位置；任意输入是基向量的加权和，输出就是这些行的同样加权和。LLM 每一层里的"投影"（把 2048 维变成 Q、K、V，或把 MLP 升维到更高再降回来）都是这种映射。

<figure>
<svg viewBox="0 0 640 170" xmlns="http://www.w3.org/2000/svg" font-size="13">
<rect x="20" y="30" width="120" height="80" fill="#eef3fb" stroke="#4a7bd0"/><text x="80" y="20" text-anchor="middle">X [m=4, k=3]</text>
<rect x="20" y="58" width="120" height="20" fill="#cfe0fb" stroke="#4a7bd0"/><text x="80" y="73" text-anchor="middle">第 i 行</text>
<text x="160" y="75">@</text>
<rect x="190" y="30" width="80" height="120" fill="#eef3fb" stroke="#4a7bd0"/><text x="230" y="20" text-anchor="middle">W [k=3, n=2]</text>
<rect x="190" y="30" width="40" height="120" fill="#f9d9d6" stroke="#c0392b"/><text x="210" y="165" text-anchor="middle">第 j 列</text>
<text x="295" y="75">=</text>
<rect x="320" y="30" width="80" height="80" fill="#eef3fb" stroke="#4a7bd0"/><text x="360" y="20" text-anchor="middle">Y [4, 2]</text>
<rect x="320" y="58" width="40" height="20" fill="#e8c4f0" stroke="#7a3b8f"/>
<text x="420" y="60">Y[i, j] = X 第 i 行 · W 第 j 列</text>
<text x="420" y="85">一共 m×n 个点积，每个 k 次乘加</text>
<text x="420" y="110">FLOPs = 2·m·n·k</text>
</svg>
<figcaption>矩阵乘法 = m×n 个长度为 k 的点积</figcaption>
</figure>

```
Y[1,0] = 0.22669897869430974  等于 X[1]·W[:,0] = 0.22669897869430966
```

（最后几位不同是浮点加法顺序不同造成的，正常现象。）

**转置（transpose）** $W^\top$ 把行列互换，形状 `[k, n]` 变 `[n, k]`。注意力里算 $QK^\top$：$Q$ 是 `[T, d]`，$K$ 是 `[T, d]`，要让每个 query 和每个 key 做点积，必须把 $K$ 转成 `[d, T]`，结果 `[T, T]`。

## 3. 形状与广播

numpy 和 PyTorch 对形状不同的数组做逐元素运算时，按**广播（broadcasting）**规则自动扩展：

1. 从最右边的维度开始对齐；
2. 每一维要么相等，要么其中一个是 1（会被复制扩展），要么其中一个缺失（视为 1）；
3. 否则报错。

```
(Y + bias).shape = (4, 2)                     # [4,2] + [2]  -> bias 被复制到 4 行
[4,2] + [4] 报错： operands could not be broadcast together with shapes (4,2) (
[4,2] + [4,1] -> (4, 2)                       # [4,1] 被复制到 2 列
```

第二行是最常见的 bug 来源：想给每一行加一个数，却写成了 `[4]`，它会和最后一维（长度 2）对齐而失败；更糟的情况是长度碰巧相等，不报错但加错了方向。写代码时在注释里标出每个张量的形状，就是为了防这个。

## 4. 批量矩阵乘法与 einsum

真实张量有更多维度。注意力的 query 和 key 形状都是 `[B, H, T, d]`：批大小、头数、序列长度、头维度。`@` 只对**最后两维**做矩阵乘法，前面的维度当作批次逐个配对（也遵守广播）：

```python
q = rng.standard_normal((B, H, T, d))            # [2, 4, 5, 8]
k = rng.standard_normal((B, H, T, d))
s1 = q @ k.transpose(0, 1, 3, 2)                 # [B,H,T,d] @ [B,H,d,T] -> [B,H,T,T]
s2 = np.einsum("bhqd,bhkd->bhqk", q, k)          # 同一件事
```

```
scores shape (2, 4, 5, 5)  与 einsum 最大差 8.881784197001252e-16
```

`einsum` 的读法：每个字母是一个维度；输入里出现、输出里没出现的字母（这里是 `d`）被求和；其余字母保留。`"bhqd,bhkd->bhqk"` 直接写出了"对每个 batch、每个头，第 q 个 query 和第 k 个 key 在 d 维上做点积"。论文和框架源码里大量用这种写法，读懂它比记 `transpose` 的参数顺序更可靠。

## 5. 指数、对数与 softmax {#softmax}

**指数** $e^x$ 把任意实数变成正数，且保序：$x$ 大则 $e^x$ 大。**对数** $\ln x$ 是它的反函数，只对正数有定义；$\ln(ab) = \ln a + \ln b$，所以很多个概率相乘会写成对数相加，避免数字小到下溢。

**softmax** 把一组任意实数（叫 logits）变成一组和为 1 的正数，即概率分布：

$$p_i = \frac{e^{z_i / \tau}}{\sum_{j} e^{z_j / \tau}}$$

$z$ 是长度 $n$ 的向量，$p$ 也是长度 $n$、各元素在 $(0,1)$ 且和为 1，$\tau$ 是温度（默认 1）。

**为什么要减最大值。** $e^{1000}$ 在任何浮点格式里都会溢出成 `inf`，`inf/inf` 得到 `nan`。由于分子分母同乘 $e^{-c}$ 不改变结果，实现里总是取 $c = \max_j z_j$，让最大的指数恰好是 $e^0 = 1$：

```python
p = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
```

```
朴素: [nan nan nan]  稳定: [0.09   0.2447 0.6652]
fp16 最大值 65504.0 ；exp(11.0) = 59872.0 ，exp(11.1) = inf
```

在 fp16 里，logit 只要超过约 11.1 就会溢出，所以这条规则在 GPU 上不是可选项。FlashAttention 进一步把"减最大值"做成分块、边算边更新的版本（在线 softmax），见 [第 6 篇](06-flashattention.md)。

**温度** $\tau$：除以小于 1 的数会放大 logits 之间的差，分布更尖；大于 1 则更平。

```
温度 0.5: [0.842  0.114  0.0419 0.0021]
温度 1.0: [0.6095 0.2242 0.136  0.0303]
温度 2.0: [0.4344 0.2635 0.2052 0.0969]
```

<div class="viz" id="viz-01-softmax"></div>
<script src="/llm-fundamentals/assets/01-linalg.js"></script>

**后面在哪里用**：注意力把点积分数 softmax 成权重；生成时把输出 logits 除以温度再 softmax 后抽样（[第 4 篇](04-inference-kv-cache.md)）；MoE 路由也常对专家分数做 softmax 或类似归一化（[第 9 篇](09-mixture-of-experts.md)）。

## 6. 导数、偏导数、链式法则与梯度

[下一篇](01a-ml-basics.md) 和 [第 3 篇](03-training.md) 会反复"沿梯度反方向调整一组数字"。这里只讲需要的数学。

**导数**：函数 $f(x)$ 在某点的导数 $f'(x)$ 是"$x$ 增加一点点时，$f$ 增加多少倍"。几个够用的规则：$(x^2)' = 2x$，$(e^x)' = e^x$，$(\ln x)' = 1/x$，$(cx)' = c$。

**偏导数**：函数有多个输入 $f(w_1, w_2, w_3)$ 时，固定其他输入、只动 $w_i$ 得到的导数，记 $\partial f / \partial w_i$。

**梯度**：所有偏导数排成的向量 $\nabla f = [\partial f/\partial w_1, \dots]$，形状和输入 $w$ 完全一样。它指向 $f$ 增长最快的方向；所以沿 $-\nabla f$ 走一小步，$f$ 会变小。

**链式法则**：若 $f(u)$ 且 $u = g(w)$，则 $\frac{\partial f}{\partial w} = \frac{\partial f}{\partial u} \cdot \frac{\partial u}{\partial w}$。复杂函数拆成一串简单函数后，导数就是一串局部导数相乘。反向传播就是在计算图上自动做这件事。

例子：$f(w) = (w \cdot x - y)^2$，$w, x$ 是长度 3 的向量，$y$ 是一个数。令 $u = w \cdot x - y$，则 $f = u^2$：

$$\frac{\partial f}{\partial w} = \underbrace{2u}_{\partial f/\partial u} \cdot \underbrace{x}_{\partial u/\partial w} = 2(w \cdot x - y)\,x$$

结果是长度 3 的向量，和 $w$ 同形状。用 PyTorch 自动求导核对：

```python
x = torch.tensor([1.0, 2.0, 3.0]); y = torch.tensor(4.0)
w = torch.tensor([0.5, -0.5, 1.0], requires_grad=True)
f = (w @ x - y) ** 2
f.backward()                     # w.grad: [3]，与 w 同形状
w2 = w.detach() - 0.01 * w.grad  # 沿负梯度走一小步
```

```
f = 2.25  autograd: [-3.0, -6.0, -9.0]  手算: [-3.0, -6.0, -9.0]
沿负梯度走 0.01 后 f = 1.1663998365402222
```

$w \cdot x = 2.5$，$u = -1.5$，$2u\,x = [-3, -6, -9]$，和自动求导一致；走一步后 $f$ 从 2.25 降到 1.17。

## 7. 数一次矩阵乘法要多少计算

`[m, k] @ [k, n]` 有 $m \times n$ 个输出，每个是长度 $k$ 的点积：$k$ 次乘法和约 $k$ 次加法。所以

$$\text{FLOPs} = 2mnk$$

FLOPs 是浮点运算次数（floating-point operations）。这个公式是后面所有性能估算的基础：

- 一个形状 `[d_in, d_out]` 的权重矩阵处理 $T$ 个 token：$2 \cdot T \cdot d_{in} \cdot d_{out}$ FLOPs，也就是每个参数每个 token 2 次。这就是"推理每 token 约 2 × 参数量 FLOPs"的来源。
- 注意力的 $QK^\top$：`[T, d] @ [d, T]`，$2T^2 d$ FLOPs——随长度平方增长，这是长上下文贵的原因之一。

实测（Mac mps，fp16，4096³）：

```
mps fp16 4096x4096x4096: 137.4 GFLOP，62.32 ms，2.21 TFLOP/s
```

同一脚本在同一台 Mac 上多次运行，结果在 0.44–2.21 TFLOP/s 之间波动（GPU 是否预热、机器是否在做别的事都会影响），所以在笔记本上计时要多跑几次取稳定值，你的数字和这里不同是正常的。数据中心 GPU 的 bf16 稠密算力是这个的几百倍；"一个操作能不能达到这个峰值"是 [第 5 篇](05-gpu-performance-model.md) 的主题。

## 8. 低秩分解

一个 `[m, n]` 矩阵有 $mn$ 个数。如果它能写成 `[m, r]` @ `[r, n]` 且 $r$ 远小于 $m, n$，只需存 $r(m+n)$ 个数。$r$ 叫秩（rank）：矩阵里真正独立的方向有几个。

奇异值分解（Singular Value Decomposition，SVD）把任意矩阵写成 $M = U \Sigma V^\top$，$\Sigma$ 对角线上的奇异值从大到小排列，表示每个方向的"分量大小"。只保留前 $r$ 个，就得到误差最小的秩 $r$ 近似。

实验：构造一个 `[512, 512]`、真实秩 16 加少量噪声的矩阵：

```
前 20 个奇异值： [612.1 609.7 576.  563.3 547.2 525.3 507.8 498.2 493.1 482.5 475.7 463.9
 461.8 442.6 403.  397.    0.4   0.4   0.4   0.4]
秩  4: 相对误差 0.8134，参数 4096 vs 原 262144
秩 16: 相对误差 0.0024，参数 16384 vs 原 262144
秩 64: 相对误差 0.0020，参数 65536 vs 原 262144
```

第 17 个奇异值开始骤降到 0.4，说明只有 16 个有效方向；秩 16 用 1/16 的参数就几乎无损，再多也没用，少了误差很大。

**后面在哪里用**：

- DeepSeek 系列的多头潜在注意力（Multi-head Latent Attention，MLA）把每个 token 的 K、V 先压成一个低维向量缓存，用时再投影回来，KV 缓存因此变小（[第 11 篇](11-kv-compression.md)）。DeepSeek-V4-Flash 的 config 里 `q_lora_rank: 1024`、`o_lora_rank: 1024` 也是这种"先降到 1024 维再升回"的低秩结构。
- Qwen4-35B-A3B 的 config 有 `hc_lowrank: 256`，模型卡写作"Bottleneck Rank: 256"。
- 低秩适配（Low-Rank Adaptation，LoRA）在微调时冻结原矩阵，只训练一个低秩增量 `[m, r] @ [r, n]`（[第 15 篇](15-post-training-rl.md) 会用到）。

<div class="callout prod"><strong>生产中怎么做：</strong>上面每一项在生产系统里都有固定写法。注意力的"批量点积 + 稳定 softmax + 加权求和"不会按公式分三步算，而是融合成一个 kernel（FlashAttention、FlashInfer），只在片上存储里维护每行的最大值和累加和；矩阵乘法用 bf16/FP8 输入、fp32 累加，避免精度损失；softmax 和归一化之类对精度敏感的步骤在 fp32 里做。框架层面，PyTorch 的自动求导会为每个操作记录反向函数，训练框架只需写前向。</div>

## 读论文时怎么定位

这一篇的数学在论文里常以三种形式出现，读到时可以直接换算：

- **"复杂度从 $O(T^2)$ 降到 $O(T)$ 或 $O(Tk)$"**：回到第 7 节，算出具体 FLOPs 和要读的字节数，再看它省的是算力还是带宽（[第 5 篇](05-gpu-performance-model.md)）。
- **"用低秩/投影/量化近似某个矩阵"**：问秩或位宽是多少、近似误差在哪些任务上量过；参数减少不等于速度提升，要看实际读的字节数。
- **"用 key 的统计量（均值、最大最小值）估计点积"**：这是点积上界或近似，问它会不会漏掉真正分数最高的 key（[第 14 篇](14-reading-papers.md) 有一个小实验）。

## 动手练习

1. 用 `einsum` 写出 GQA 的打分：`q` 形状 `[B, 16, T, 256]`，`k` 形状 `[B, 2, T, 256]`（Qwen4 的 QSA 层），每 8 个 q 头共享 1 个 k 头。**提示**：先把 q reshape 成 `[B, 2, 8, T, 256]`。**预期**：结果 `[B, 2, 8, T, T]`，与把 k 复制 8 次后再算的结果完全一致。
2. 修改脚本里的 softmax，令 `z = [1000, 1001, 1002]` 并转成 `torch.float16` 分别跑朴素和稳定版本。**预期**：朴素版本得到 `nan`，稳定版本得到约 `[0.09, 0.245, 0.665]`。
3. 对 $f(w) = \ln(1 + e^{w \cdot x})$ 手算梯度并用 autograd 核对。**预期**：$\nabla f = \frac{e^{w\cdot x}}{1 + e^{w\cdot x}}\,x$；第 6 节的 $w, x$ 下 $w \cdot x = 2.5$，系数约 0.924，梯度约 `[0.924, 1.848, 2.772]`。
4. 计算 Qwen4-35B-A3B 一层 QSA 的 Q 投影（`[2048, 16×256]`）在 prefill 32K token 时的 FLOPs。**预期**：$2 \times 32768 \times 2048 \times 4096 \approx 5.5 \times 10^{11}$，即约 550 GFLOPs。

## 延伸阅读

- 3Blue1Brown，[Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra)，尤其 [第 3 章 线性变换与矩阵](https://www.3blue1brown.com/lessons/linear-transformations) 和 [第 9 章 点积](https://www.3blue1brown.com/lessons/dot-products)。
- [NumPy 广播规则](https://numpy.org/doc/stable/user/basics.broadcasting.html)、[torch.einsum 文档](https://pytorch.org/docs/stable/generated/torch.einsum.html)。
