---
title: 训练是怎么跑起来的：损失、反向传播、优化器与混合精度
desc: 从一个 token 的交叉熵出发，走完反向传播、显存账本、AdamW 与 Muon、学习率调度、BF16/FP8 混合精度和 6ND 算力估算，全部配真实数字
date: 2026/12/26
---

**这一篇解决什么问题**：[上一篇](02-gpt-from-scratch.md)搭好了 GPT 的前向计算，但参数是随机的。这一篇讲参数怎样被训练出来，以及训练一个大模型时显存、精度和算力分别花在哪里。

**读完能做什么**：
- 手写一个线性层 + 交叉熵的反向传播，并与 PyTorch 自动求导（autograd）逐元素对上；
- 给定模型和 batch，估出训练需要多少显存，说清每一部分的来源；
- 看懂 DeepSeek-V4、Qwen3.8-Flash-Next、Kimi K2 报告里"优化器"和"FP8 训练"章节在做什么；
- 用 $6ND$ 估算一次预训练的 FLOPs 和 GPU 小时。

**预计用时**：约 12 小时（阅读 5 小时 + 跑代码和做练习 7 小时）。参数、损失、梯度下降的最基本概念见 [机器学习最小必要基础](01a-ml-basics.md)，本篇默认你读过它。

完整代码：[03_training.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/03_training.py)（Apple Silicon 上约 15–20 秒跑完）。下文所有数字都来自这份代码在 M 系列 Mac（MPS）上的真实输出。

讲法顺序参考了 Karpathy 的 [micrograd](https://github.com/karpathy/micrograd)（先标量计算图、再反向遍历）和 Hugging Face 的 [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)（先算显存账本，再讲重计算、梯度累积和混合精度）。

## 1. 一步训练做了什么

一个训练步（step）只有四件事：

1. **前向**：输入 token 序列，模型输出每个位置对下一个 token 的打分；
2. **算损失**：把打分和真实的下一个 token 比，得到一个标量；
3. **反向**：算出损失对每个参数的偏导数，即梯度（gradient）；
4. **更新**：优化器（optimizer）用梯度修改参数。

```python
for batch in data:                       # batch: [B, T+1] 个 token id
    logits = model(batch[:, :-1])        # [B, T, V]
    loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
    loss.backward()                      # 给每个参数填 .grad
    opt.step(); opt.zero_grad()          # 用 .grad 更新参数
```

下面按这四步逐个展开，然后讲把它放大到几百亿参数时显存、数值精度和算力三件事怎么处理。

## 2. 下一个 token 预测与交叉熵

### 2.1 从 logits 到概率

模型最后一层输出 logits $z \in \mathbb{R}^V$，$V$ 是词表大小（Llama-3.1-8B 的 $V=128256$）。logits 是任意实数，要先用 softmax 变成概率分布：

$$p_i = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}$$

$p_i$ 是"下一个 token 是第 $i$ 个词"的概率，所有 $p_i$ 加起来等于 1。分母记作 $Z$（归一化因子）。

### 2.2 损失：正确答案的负对数概率

训练目标是让真实的下一个 token $y$ 的概率尽量大。交叉熵损失（Cross-Entropy Loss）只看这一个概率：

$$\mathcal{L} = -\log p_y = -z_y + \log Z$$

- $p_y=1$（完全确定且正确）时 $\mathcal{L}=0$；
- $p_y$ 越小，$\mathcal{L}$ 越大，没有上界。

对一个 batch 里 $B\times T$ 个位置取平均，就是训练曲线上画的 loss。

**初始化时 loss 应该是多少**：随机初始化的模型对所有词几乎一视同仁，$p_y\approx 1/V$，于是 $\mathcal{L}\approx \ln V$。Llama-3.1 词表下是 $\ln 128256 = 11.76$。如果你的第一个 step 打印出 30，说明初始化或 logits 尺度有问题。代码 (a) 部分用 $V=10$ 的小例子，打印：

```
初始 loss = 2.2176   ln(V) = 2.3026
```

loss 的单位是 nat（自然对数）。$e^{\mathcal{L}}$ 叫困惑度（perplexity）：loss = 2 意味着模型平均相当于在 $e^2\approx 7.4$ 个候选里犹豫。

**数值实现**：直接算 $e^{z_i}$ 在 $z_i=100$ 时就溢出了。实际实现先减去最大值：

$$\log Z = m + \log\sum_j e^{z_j - m},\qquad m=\max_j z_j$$

这样指数的最大值是 $e^0=1$，不会溢出。PyTorch 的 `F.cross_entropy` 内部就是 `log_softmax` + 取负，再按目标取值。

## 3. 反向传播：沿计算图倒着走一遍

### 3.1 链式法则在图上的样子

前向计算是一张有向无环图：节点是张量，边是运算。损失是图的终点。反向传播（Backpropagation）从终点出发，按**拓扑序的逆序**访问每个节点，对每个节点做一件事：

> 已知"损失对我的输出的梯度"，用我自己的局部导数，算出"损失对我的每个输入的梯度"，并**累加**到输入节点上。

累加是因为一个张量可能被多处使用（例如残差连接里的 $x$ 同时进了子层和加法），每条路径的贡献要相加。

<figure>
<svg viewBox="0 0 640 170" style="width:100%;height:auto" font-size="13">
<defs><marker id="a3" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8z" fill="#333"/></marker>
<marker id="a3r" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8z" fill="#c53030"/></marker></defs>
<g fill="none" stroke="#333">
<rect x="10" y="30" width="80" height="36" rx="5"/><rect x="10" y="90" width="80" height="36" rx="5"/>
<rect x="150" y="60" width="100" height="36" rx="5"/><rect x="300" y="60" width="110" height="36" rx="5"/><rect x="460" y="60" width="80" height="36" rx="5"/>
<path d="M90,48 L150,70" marker-end="url(#a3)"/><path d="M90,108 L150,86" marker-end="url(#a3)"/>
<path d="M250,78 L300,78" marker-end="url(#a3)"/><path d="M410,78 L460,78" marker-end="url(#a3)"/></g>
<text x="20" y="53">x [B,D]</text><text x="20" y="113">W [D,V]</text>
<text x="160" y="83">z=xW+b [B,V]</text><text x="305" y="83">log_softmax</text><text x="475" y="83">L 标量</text>
<g stroke="#c53030" fill="none"><path d="M460,110 L410,110" marker-end="url(#a3r)"/><path d="M300,110 L250,110" marker-end="url(#a3r)"/><path d="M150,118 L90,130" marker-end="url(#a3r)"/></g>
<g fill="#c53030"><text x="330" y="130">∂L/∂z=(p−onehot)/B</text><text x="120" y="155">∂L/∂W=xᵀ·∂L/∂z</text><text x="480" y="130">1</text></g>
<text x="10" y="18">黑色：前向；红色：反向，按逆拓扑序传播梯度</text>
</svg>
<figcaption>线性层 + softmax 交叉熵的计算图。反向从 ∂L/∂L=1 出发，每个节点用局部导数把梯度传给输入。</figcaption>
</figure>

### 3.2 线性层 + softmax 交叉熵的手写反向

前向：$x$ 形状 $[B,D]$，$W$ 形状 $[D,V]$，$b$ 形状 $[V]$，$z=xW+b$ 形状 $[B,V]$，损失是 $B$ 行交叉熵的平均。

第一步，损失对 logits 的梯度。对 $\mathcal{L}=-z_y+\log Z$ 求导，$\partial \log Z/\partial z_i = p_i$，$\partial(-z_y)/\partial z_i$ 在 $i=y$ 时为 $-1$，其余为 0：

$$\frac{\partial \mathcal{L}}{\partial z} = \frac{1}{B}\left(p - \text{onehot}(y)\right) \quad [B, V]$$

这个结果很干净：预测概率减去正确答案，再除以 batch 大小（因为损失取了平均）。

第二步，经过矩阵乘法 $z=xW$。记 $G=\partial\mathcal{L}/\partial z$：

$$\frac{\partial \mathcal{L}}{\partial W} = x^\top G \ \ [D,V],\qquad \frac{\partial \mathcal{L}}{\partial b} = \sum_{\text{batch}} G \ \ [V],\qquad \frac{\partial \mathcal{L}}{\partial x} = G W^\top \ \ [B,D]$$

判断写没写对的最快办法是对 shape：$\partial\mathcal{L}/\partial W$ 必须和 $W$ 同形 $[D,V]$，能拼出这个形状的只有 $x^\top G$。

```python
p = logp.exp()                     # p: [B, V]
dz = p.clone()
dz[torch.arange(B), y] -= 1
dz /= B                            # dz: [B, V]
dW = x.T @ dz                      # dW: [D, V]
db = dz.sum(0)                     # db: [V]
dx = dz @ W.T                      # dx: [B, D]  传给上一层
```

与 autograd 对比（float64）：

```
dW: shape=(8, 10)  max|手写-autograd| = 5.55e-17
db: shape=(10,)  max|手写-autograd| = 1.39e-17
dx: shape=(4, 8)  max|手写-autograd| = 3.47e-18
```

误差在 float64 舍入量级，说明两边算的是同一个东西。

**一个推论**：一个矩阵乘法 $[B,D]\times[D,V]$ 的前向要 $2BDV$ 次浮点运算（乘和加各算一次），反向要算 $dW$ 和 $dx$ 两个同样大小的矩阵乘，共 $4BDV$。所以**反向约为前向的 2 倍**，一步训练约为前向的 3 倍。第 9 节的 $6ND$ 就从这里来。

### 3.3 autograd 存了什么

看 $dW = x^\top G$：反向时要用到前向的输入 $x$。所以 autograd 在前向时把这类张量（激活值，activations）留在显存里，等反向用完再释放。每个运算存什么由它的导数公式决定：矩阵乘法存输入，softmax 存输出，GELU 存输入。

这就是训练比推理多出来的那一大块显存。下一节把它算清楚。

## 4. 训练显存账本

训练时显存里有四类东西（这个分法和 Ultra-Scale Playbook 一致）：

1. 权重（weights）
2. 梯度（gradients），和权重一一对应
3. 优化器状态（optimizer states），例如 Adam 每个参数存两个数
4. 激活值，和 batch 大小、序列长度成正比

### 4.1 每参数字节数

生产里的标准做法是 BF16 混合精度 + AdamW。每个参数占：

| 项目 | 格式 | 字节 |
|---|---|---|
| 权重（前向、反向用） | BF16 | 2 |
| 梯度 | BF16 | 2 |
| 主权重（master weights，优化器更新的那份） | FP32 | 4 |
| Adam 一阶矩 $m$ | FP32 | 4 |
| Adam 二阶矩 $v$ | FP32 | 4 |
| **合计** | | **16** |

为什么要多存一份 FP32 主权重，第 7 节用实验解释。有的框架把梯度也存成 FP32（Playbook 提到 nanotron 这样做），那就是 20 字节/参数。

**真实模型的静态部分**（代码开头打印）：

```
DeepSeek-V4-Flash(总参 284B): BF16权重 568 + BF16梯度 568 + FP32主权重 1136 + Adam m,v 2272 = 4544 GB (若全用 Muon 只存一份动量: 3408 GB)
Llama-3.1-8B: BF16权重 16 + BF16梯度 16 + FP32主权重 32 + Adam m,v 64 = 128 GB (若全用 Muon 只存一份动量: 96 GB)
```

DeepSeek-V4-Flash 的 284B 总参数来自其技术报告。这是朴素账本：DeepSeek-V4 实际大部分参数用 Muon（第 5 节），还做了 ZeRO 切分和低精度存储，真实数字要看报告的具体设计。这里的 GB 是十进制（$10^9$ 字节；1 GiB = $2^{30}$ 字节 ≈ 1.074 GB）。要点是：**8B 模型的权重只要 16 GB，但训练状态要 128 GB，一张 80 GB 的 H100 放不下**。把这些状态切到多张卡上，是 [分布式训练](08-distributed-training.md) 里零冗余优化器（Zero Redundancy Optimizer，ZeRO）和 PyTorch 全分片数据并行（Fully Sharded Data Parallel，FSDP）要解决的问题：每张卡只存一部分权重、梯度和优化器状态。

混合专家（Mixture of Experts，MoE）模型要注意：显存按**总参数**算（所有专家都要存），计算量按**激活参数**算（每个 token 只走几个专家）。

### 4.2 激活值

Korthikanti et al. 2022（arXiv 2205.05198，第 4.1 节式 (1)，Playbook 也引用此式）给出 GPT-3 式稠密 Transformer（LayerNorm、4 倍宽 GELU MLP、带 dropout）每层要保存的激活字节数。前提：激活用 16 位存储（2 字节/元素），dropout 掩码 1 字节/元素，不做张量并行和重计算：

$$\text{每层激活字节} \approx s\,b\,h\left(34 + \frac{5\,a\,s}{h}\right)$$

$s$ 序列长度，$b$ 微批大小，$h$ 隐藏维度（即第 02 篇的 $d$；注意这里沿用论文记号，不是第 02 篇的 FFN 中间维度 $h$），$a$ 注意力头数。$34sbh$ 来自线性层输入、LayerNorm 输入、GELU 输入和 dropout 掩码等，与 $s$ 成正比；$5as^2b$ 来自注意力分数矩阵 $[b,a,s,s]$ 的 softmax 输出（2 字节）、dropout 掩码（1 字节）和 dropout 输出（2 字节），与 $s^2$ 成正比。用 [FlashAttention](06-flashattention.md) 时不存注意力矩阵（反向时重算），第二项消失。

粗估 Llama-3.1-8B（$L=32, h=4096$），$s=4096, b=1$，带 FlashAttention：$34\times4096\times4096\times32 \approx 1.8\times10^{10}$ 字节 ≈ 18 GB（17 GiB）。$s$ 加到 32K，激活变成约 146 GB（136 GiB），比静态部分还大。Llama 用 SwiGLU（中间维度 3.5h）、RMSNorm、无 dropout，常数 34 不完全适用，这里只看量级。**长序列训练时激活是主要矛盾。**

### 4.3 实测：小 GPT 的显存

代码 (b) 部分构造一个 2951 万参数的 GPT（8 层，$h=512$，词表 4096，LayerNorm + GELU MLP），全 FP32 + AdamW，用 `torch.autograd.graph.saved_tensors_hooks` 统计 autograd 为反向保存的张量：

```
参数量 N = 29.51M,  FP32 权重 = 112.6 MiB
梯度 = 112.6 MiB,  AdamW 状态(m,v) = 225.1 MiB
激活(B=8, T=256, 不重计算) = 784.3 MiB
激活(激活重计算)            = 80.0 MiB
激活(B= 4, T=256) = 444.2 MiB
激活(B=16, T=256) = 1464.6 MiB
合计(不重计算) = 1234.6 MiB = 16 字节/参数 x N + 激活
```

读法：
- 梯度和权重一样大，AdamW 状态是权重的 2 倍，和表格一致（这里全 FP32：4+4+8=16 字节/参数）。
- 这么小的模型在 $B=8,T=256$ 下，激活（784 MiB）已是静态部分（450 MiB）的 1.7 倍。（代码里 1 MiB = $2^{20}$ 字节。）
- 激活随 batch 近似线性增长（444 → 784 → 1465 MiB；不完全按比例，因为有与 batch 无关的部分）。

<div class="viz" id="mem-calc"></div>
<script src="/llm-fundamentals/assets/03-mem-calc.js"></script>

### 4.4 激活重计算

激活重计算（Activation Recomputation，也叫 gradient checkpointing）：前向时只保留每层的输入，层内中间结果丢掉；反向到这一层时用保存的输入再跑一遍该层前向，重建中间结果。代价是多算一次前向。

```python
x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
```

实测（同一个小 GPT，$B=8,T=256$）：激活从 784 MiB 降到 80 MiB；每步前向+反向的耗时增加约 20%–40%。MPS 上计时抖动大，绝对值随机器和负载变化，几次运行分别是 590→713、596→788、621→831、316→444 ms，即 +21% 到 +40%。Playbook 给出的整层重计算代价是"最多 30–40%"。

生产中用**选择性重计算**（selective recomputation）：只丢弃占显存多、重算便宜的部分（典型是注意力内部）。FlashAttention 本身就在反向重算注意力分数，所以用它就已经在做选择性重计算。DeepSeek-V4 报告还提到在 autograd 框架上扩展了"张量级 checkpointing"，做更细粒度的重计算控制。

### 4.5 梯度累积

如果想要的 batch（例如 1M token）一次放不进显存，就把它拆成若干微批（micro-batch），每个微批做前向+反向，梯度累加在 `.grad` 里，攒够了再做一次 `opt.step()`：

```python
for i, mb in enumerate(micro_batches):        # 每个 mb: [mbs, T]
    loss = compute_loss(model, mb) / len(micro_batches)   # 除以份数 = 取平均
    loss.backward()                           # .grad 累加
opt.step(); opt.zero_grad()
```

全局 batch = 微批大小 × 累积步数 × 数据并行份数。激活显存只取决于微批大小。代价是串行跑多次，变慢；多卡时这些微批可以并行，就是数据并行（见 [08 篇](08-distributed-training.md)）。

## 5. 优化器：SGD → AdamW → Muon

优化器拿到梯度 $g$ 后决定参数改多少。

### 5.1 SGD 与动量

随机梯度下降（Stochastic Gradient Descent，SGD）：$\theta \leftarrow \theta - \eta g$，$\eta$ 是学习率。"随机"是因为每步只用一个 batch 估计梯度。

加动量（momentum）：维护梯度的指数滑动平均 $m \leftarrow \beta m + g$，用 $m$ 代替 $g$ 更新。它把多步的梯度平均起来，减少噪声。每参数多存 1 个数。

### 5.2 Adam 与 AdamW

Adam 再维护梯度平方的滑动平均 $v$，用它给每个参数单独缩放步长：

$$m \leftarrow \beta_1 m + (1-\beta_1) g,\quad v \leftarrow \beta_2 v + (1-\beta_2) g^2,\quad \theta \leftarrow \theta - \eta\,\frac{\hat m}{\sqrt{\hat v}+\epsilon}$$

$\hat m,\hat v$ 是对初期偏差的修正（除以 $1-\beta^t$）。$m/\sqrt{v}$ 的量级大约是 1，与梯度本身的大小无关，所以一个学习率能同时适用于梯度大小差几个数量级的参数。代价：每参数 2 个 FP32 状态，8 字节。

AdamW（Loshchilov & Hutter）把权重衰减（weight decay，每步把参数往 0 拉一点：$\theta \leftarrow \theta - \eta\lambda\theta$）从梯度里拿出来单独做。Adam 里把衰减项加进梯度会被 $\sqrt{v}$ 缩放，效果不对；AdamW 直接作用在参数上。2023–2024 年的大模型几乎都用 AdamW。

### 5.3 Muon：把动量矩阵正交化

Muon（MomentUm Orthogonalized by Newton-Schulz，Keller Jordan 2024）只用于**二维的隐藏层权重矩阵**。做法：

1. 和 SGD 一样维护动量 $M$（形状同权重 $[d_\text{out}, d_\text{in}]$），并用 Nesterov 形式（更新时用 $g + \beta M$，即先按动量往前看一步再取方向，而不是直接用 $M$）；
2. 对更新矩阵做正交化：若 $M = USV^\top$（奇异值分解），用 $UV^\top$ 代替 $M$，即把所有奇异值都设为 1；
3. 用这个矩阵更新权重。

为什么这样做：动量矩阵的奇异值通常极不均匀，少数方向占了绝大部分幅度。正交化后每个方向的步长一样，原来幅度小的方向也能被学到。原作者的说明是经验上有效，理论动机来自对 Shampoo 的分析。

SVD 在 GPU 上很慢，所以用 Newton-Schulz 迭代近似：先把 $X$ 归一化使最大奇异值不超过 1，然后反复做一个只含矩阵乘法的多项式变换，把每个奇异值往 1 推：

```python
def newton_schulz(G, steps=5):          # G: [d_out, d_in]
    a, b, c = 3.4445, -4.7750, 2.0315   # Keller Jordan 的系数
    X = G / (G.norm() + 1e-7)
    if X.shape[0] > X.shape[1]: X = X.T # 让 X@X.T 更小
    for _ in range(steps):
        A = X @ X.T                     # [r, r]
        X = a * X + (b * A + c * A @ A) @ X
    return X                            # 奇异值≈1，奇异向量不变
```

实测：一个奇异值从 0.0004 到 0.457 分布的矩阵，5 步后变成 0.19–1.20。这组系数是故意调的：不追求精确到 1，而是追求少数几步就把小奇异值拉起来。

Muon 的状态只有一份动量，每参数 4 字节（FP32），比 AdamW 少一半。嵌入层、输出层、归一化层权重和偏置仍用 AdamW（原作者明确这么建议）。

### 5.4 实测对比

代码 (d) 部分：用一个固定的随机小网络（"教师网络"）生成 32 类标签，训练一个 3 个线性层（2 个隐藏层）的 MLP 拟合，每种优化器 600 步，打印全数据集 loss（初值约为 $\ln 32=3.466$）：

```
优化器                     step0   step50  step100  step200  step400  step599
SGD lr=0.1                3.446    3.080    2.835    2.036    0.949    0.515
SGD+mom lr=0.05           3.452    2.393    1.163    0.410    0.055    0.010
Adam lr=1e-3              3.425    2.281    1.287    0.596    0.190    0.063
AdamW lr=1e-3 wd=0.1      3.425    2.287    1.298    0.609    0.207    0.078
Muon(隐藏层)+AdamW        3.439    2.372    1.099    0.224    0.012    0.001
```

这是玩具任务，学习率没有逐个调优，不能据此排名。能看出的是：纯 SGD 明显慢；加动量后提升很大；Muon 只替换了中间一层矩阵的优化器，后半程下降最快。

<div class="callout prod"><strong>生产中怎么做（优化器）：</strong>
<ul>
<li><strong>Kimi K2</strong>（arXiv 2507.20534）：用 Muon，加权重衰减和"一致的更新 RMS 缩放"；扩大规模时发现 Muon 更容易出现注意力 logits 爆炸（9B 激活/53B 总参的试验模型里最大 logit 很快超过 1000），于是提出 QK-Clip：每步更新后，若某个头的最大注意力 logit 超过阈值 τ，就按比例缩小该头的 query/key 投影权重。整体称为 MuonClip。</li>
<li><strong>DeepSeek-V4</strong>（arXiv 2606.19348）：大部分模块用 Muon；嵌入层、预测头、mHC 模块的静态偏置与门控因子、所有 RMSNorm 权重用 AdamW。动量 0.95、权重衰减 0.1，并把每个更新矩阵的 RMS 缩放到 0.18 以复用 AdamW 的学习率。Newton-Schulz 做 10 步、分两段系数（前 8 步快速收敛，后 2 步把奇异值稳定在 1），并观察到 NS 用 BF16 矩阵乘也稳定。因为可以直接对 query 和 KV 做 RMSNorm，没有用 QK-Clip。Muon 需要完整梯度矩阵，与 ZeRO 按元素切分冲突，报告为此设计了混合 ZeRO 策略：稠密参数用背包算法把整块矩阵分配给各 rank，MoE 专家逐个独立优化（3.4.1 节）。</li>
<li><strong>Qwen3.8-Flash-Next</strong>（arXiv 2608.30320）：Muon 为主优化器（动量 0.95），NS 用 8 步、Polar Express 方法（Amsel et al. 2025）的逐步系数（每一步一组不同的 $a,b,c$）；Muon 只给真正作为线性映射的矩阵（注意力 q/k/v/o、Gated DeltaNet（GDN，一种线性注意力层，见第 13 篇）输入输出投影、专家 fc1/fc2 等）；嵌入、输出头、MoE 路由器仍用 AdamW（路由器用 Muon 会让训练早期不稳定）。Megatron 里融合存储的矩阵（如 qkv、SwiGLU 的 gate/up）要先拆开，对每个子矩阵分别做 NS，否则会混合不相关子块的奇异方向。</li>
</ul>
结论：2025–2026 年的头部开放模型训练，矩阵参数用 Muon、其余用 AdamW 已经是主流组合；工程难点在分布式切分下怎么拿到完整矩阵，以及注意力 logits 的稳定性。</div>

## 6. 学习率调度与梯度裁剪

### 6.1 预热 + 衰减

学习率 $\eta$ 不是常数：

- **预热（warmup）**：前几百到几千步从 0 线性升到峰值。初期 Adam 的 $v$ 估计不准、参数随机，大步长容易发散。
- **余弦衰减（cosine decay）**：之后按余弦曲线降到峰值的 10% 或 0。缺点是总步数必须事先定好，曲线形状依赖它。
- **WSD（Warmup-Stable-Decay）**：MiniCPM（arXiv 2404.06395）提出。预热后长时间保持峰值，最后一小段快速衰减。报告观察到 loss 在衰减阶段显著下降。好处是稳定段的任意 checkpoint 都可以接一段衰减得到一个可用模型，不需要预先定总 token 数，便于持续训练和做数据量的 scaling 实验。

<figure>
<svg viewBox="0 0 640 180" style="width:100%;height:auto" font-size="12">
<line x1="40" y1="150" x2="620" y2="150" stroke="#333"/><line x1="40" y1="150" x2="40" y2="15" stroke="#333"/>
<text x="5" y="25">η峰值</text><text x="560" y="170">训练步数</text>
<path d="M40,150 L80,30 C 250,30 400,120 620,140" fill="none" stroke="#3182ce" stroke-width="2"/>
<path d="M40,150 L80,30 L520,30 L620,140" fill="none" stroke="#dd6b20" stroke-width="2" stroke-dasharray="6,3"/>
<text x="300" y="60" fill="#3182ce">余弦衰减</text><text x="300" y="24" fill="#dd6b20">WSD：稳定段 + 末段衰减</text>
<text x="45" y="170">预热</text>
</svg>
<figcaption>两种学习率调度。WSD 的稳定段可以任意延长，衰减段通常占总步数一小部分。</figcaption>
</figure>

### 6.2 梯度裁剪

把所有参数的梯度拼成一个向量，算它的 L2 范数；如果超过阈值（常用 1.0），整体按比例缩小：

```python
total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

它防止个别坏 batch 产生的超大梯度把参数一次推坏。`total_norm` 也是最该监控的指标之一：梯度范数突然飙升通常先于 loss 尖峰出现。

## 7. 混合精度：FP32、BF16、FP16、FP8

### 7.1 浮点格式

浮点数 = 符号位 × 尾数 × 2^指数。**指数位决定范围，尾数位决定精度**：

| 格式 | 指数位 | 尾数位 | 最大值 | 最小正规数 | eps（1 之后的间距） |
|---|---|---|---|---|---|
| FP32 | 8 | 23 | 3.4e38 | 1.2e-38 | 1.2e-7 |
| BF16 | 8 | 7 | 3.4e38 | 1.2e-38 | 7.8e-3 |
| FP16 | 5 | 10 | 65504 | 6.1e-5 | 9.8e-4 |
| FP8 E4M3 | 4 | 3 | 448 | 1.6e-2 | 0.125 |
| FP8 E5M2 | 5 | 2 | 57344 | 6.1e-5 | 0.25 |

数值来自 `torch.finfo` 的实际输出。BF16 就是 FP32 截掉低 16 位尾数：范围与 FP32 相同，精度只有约 2–3 位有效十进制数字。下面的交互图可以逐位翻转看值，也可以输入一个数看它在各格式下被舍入成什么：

<div class="viz" id="fp-explorer"></div>
<script src="/llm-fundamentals/assets/03-fp-explorer.js"></script>

### 7.2 实验：低精度会出什么问题

代码 (c) 部分，几个数转成各格式再转回：

```
原值      : ['1.0033333', '70000', '1e-06', '3.1415927']
bfloat16     : ['1', '70144', '9.983778e-07', '3.140625']
float16      : ['1.0029297', 'inf', '1.013279e-06', '3.140625']
float8_e4m3fn: ['1', 'nan', '0', '3.25']
```

- $1+1/300$ 在 BF16 里变成 1：比 eps/2 小的增量直接丢失。
- 70000 在 FP16 里溢出成 inf，BF16 没问题。
- E4M3 没有 inf，溢出变 NaN；1e-6 下溢成 0。

**为什么需要 FP32 主权重**：把 1.0 加上 10000 次 1e-3（模拟用很小的学习率反复更新一个权重）：

```
1.0 + 10000 x 1e-3 在 float32   中累加 = 11.0008  (真值 11.0)
1.0 + 10000 x 1e-3 在 bfloat16  中累加 = 1.0000  (真值 11.0)
1.0 + 10000 x 1e-3 在 float16   中累加 = 4.0000  (真值 11.0)
```

BF16 里 1.0 附近的间距是 0.0078，加 0.001 每次都被舍掉，权重一步也没动。训练后期的更新量通常比权重小 3 个数量级以上，所以**权重更新必须在 FP32 里做**，前向/反向再用 BF16 副本。这就是 16 字节/参数里那 4 字节主权重的来源。

### 7.3 为什么 BF16 成了默认

FP16 精度比 BF16 高，但范围太小：梯度常常小于 6e-5，会下溢成 0。FP16 训练要用**损失缩放（loss scaling）**：反向前把 loss 乘一个大数 $S$（如 65536），梯度整体放大到 FP16 能表示的范围，更新前再除以 $S$。实验：

```
小梯度 FP16 直接转换: [0.0, 1.19e-07, 2.998e-05]
乘 65536 后转 FP16 再除回: [9.997e-09, 1.0000e-07, 2.9996e-05]
```

$S$ 太大又会上溢成 inf，所以实际用动态损失缩放：出现 inf 就跳过这一步并把 $S$ 减半，连续若干步正常再加倍（PyTorch 的 `torch.amp.GradScaler`）。

BF16 范围和 FP32 一样，不需要损失缩放，从 A100 起的 NVIDIA GPU 都有 BF16 张量核心（Tensor Core，GPU 上专做矩阵乘的单元），于是成了默认。BF16 混合精度的 PyTorch 写法：

```python
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    loss = compute_loss(model, batch)   # 矩阵乘在 BF16，softmax/归一化等自动保留 FP32
loss.backward()
```

BF16 混合精度并不省"权重+梯度+优化器"的显存（Playbook 也指出这一点：16 字节和纯 FP32 一样多），省的是**激活显存**和**计算时间**（BF16 张量核心吞吐远高于 FP32）。

### 7.4 FP8 训练

H100 的 FP8 矩阵乘理论吞吐是 BF16 的 2 倍。难点是 E4M3 只有 448 的最大值和 3 位尾数：传统做法是整个张量共用一个缩放因子（按最大绝对值对齐到 448），只要有一个离群值，其他值就被挤到下溢区。

DeepSeek-V3（arXiv 2412.19437，第 3.3 节）首次公开在超大规模上用 FP8 预训练，做法：

- **细粒度缩放**：激活按 $1\times128$ 的小块（每个 token 每 128 个通道）各自算缩放因子，权重按 $128\times128$ 块各自算。离群值只影响自己那一小块。
- **全部用 E4M3**：以前的做法前向用 E4M3、反向用 E5M2（要范围）。细粒度缩放相当于小块共享指数，补上了范围，所以反向也用精度更高的 E4M3。
- **提高累加精度**：报告实测 H800 上 FP8 矩阵乘的张量核心累加只保留约 14 位，K=4096 时最大相对误差接近 2%。解决方法是每累加 128 个元素就把部分和搬到 CUDA 核心的 FP32 寄存器里累加，缩放因子也在这一步乘上。
- **哪些不用 FP8**：嵌入、输出头、MoE 门控、归一化、注意力运算保持 BF16/FP32；主权重、权重梯度和优化器状态用更高精度存储。
- **在线计算缩放因子**：每个小块现算最大值，不用历史最大值推断。
- 结果：在约 1T token 的验证实验中，相对 BF16 基线的 loss 相对误差始终低于 0.25%。

这种"小块共享缩放因子"的思路与 Blackwell GPU 硬件支持的微缩放（microscaling，MX）格式一致。DeepSeek-V4 报告进一步在后训练阶段对 MoE 专家权重和索引器的 QK 路径做 FP4 量化感知训练（quantization-aware training，QAT），发布模型的路由专家参数用 FP4 存储。

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>用 Transformer Engine 或 torchao 在 H100 上实测 BF16 vs FP8（逐张量缩放 vs 1×128 块缩放）的吞吐和 loss 差异。Apple Silicon 的 MPS 没有 FP8 矩阵乘，本文只演示了 FP8 的舍入行为。</div>

## 8. 训练稳定性

大模型训练最常见的故障是 **loss 尖峰（loss spike）**：loss 突然跳高，有时恢复，有时直接发散。常见来源和对策：

- **注意力 logits 过大**：$QK^\top$ 的值增长导致 softmax 饱和成 one-hot，梯度异常。对策：
  - QK-Norm：在算 $QK^\top$ 前对 query 和 key 各做一次归一化（DeepSeek-V4 就是这样做的，所以不需要 QK-Clip）；
  - QK-Clip（Kimi K2）：用于多头潜在注意力（Multi-head Latent Attention，MLA，见第 11 篇）这类推理时不物化完整 key、无法直接对 key 做归一化的结构，直接缩小投影权重。
- **输出 logits 漂移**：PaLM（arXiv 2204.02311）加了辅助的 z-loss $=10^{-4}\cdot\log^2 Z$，把 softmax 归一化因子 $\log Z$ 拉向 0，报告称这提高了训练稳定性。
- **坏数据或学习率过大**：监控梯度范数，配合梯度裁剪；出现尖峰时常见的操作是回滚到前一个 checkpoint、跳过对应的数据 batch 后继续训练。

## 9. 算力估算：6ND

一次预训练需要多少浮点运算？第 3.2 节说过：一个参数在前向中对每个 token 贡献一次乘加（2 FLOPs），反向是前向的 2 倍（4 FLOPs），合计 6。所以

$$C \approx 6\,N\,D$$

$N$ 是参数量（MoE 用每 token 激活参数），$D$ 是训练 token 数。这条近似来自 Kaplan et al.（arXiv 2001.08361，第 2.1 节），忽略了注意力中与上下文长度相关的项，在 $h$ 远大于 $s/12$ 时误差小；长上下文训练时要单独加上注意力的计算量。

**算例：DeepSeek-V4-Flash**（报告：13B 激活参数，32T token）：

```
DeepSeek-V4-Flash: C = 6 x 13e9 x 32e12 = 2.50e+24 FLOPs; 按 H100 BF16 稠密峰值 989 TFLOPS、MFU 40% 折算 1.75e+06 GPU 小时
```

模型算力利用率（Model FLOPs Utilization，MFU）是"模型必需的 FLOPs / 硬件峰值 FLOPs"，不计重计算；40% 是常见水平的假设，不是 DeepSeek 报告的数字。DeepSeek 实际用 FP8 并做了大量重叠优化，真实 GPU 小时会不同，这里只演示估算方法。

**模型多大、数据多少才划算**：Chinchilla（arXiv 2203.15556）在固定算力下拟合最优的 $N$ 与 $D$，得到参数和 token 应同比例增长，并用 70B 参数、1.4T token 的 Chinchilla 打败了 280B 的 Gopher，经验比例约每参数 20 个 token。现在的模型远远超出这个比例（DeepSeek-V4-Flash 是每个激活参数约 2500 token），因为 Chinchilla 只优化训练算力，而小模型多训的代价会在推理时省回来；MiniCPM 的 WSD 实验也得出比 Chinchilla 高得多的最优数据/模型比。

本篇只讲预训练的机制；SFT 与强化学习后训练复用同一套损失、反向和优化器，差别在数据和目标，见 [后训练与强化学习](15-post-training-rl.md)。

## 读论文时怎么定位

训练层面的改进论文大多落在以下几个位置，读时先判断改的是哪一处：

- **优化器**（Muon 变体、Polar Express 系数、Shampoo/SOAP）：看它在多大规模上和**调好的** AdamW 比，比的是同 token 数的 loss 还是墙钟时间；额外的矩阵运算在分布式切分下能否实现（DeepSeek-V4 和 Qwen3.8-Flash-Next 都专门写了 Muon 与 ZeRO/Megatron 融合矩阵的工程处理）。只在 1B 以下验证的新优化器离生产很远。
- **低精度**（FP8、FP4、MX 格式）：看缩放粒度、哪些算子保留高精度、累加精度怎么保证，以及验证的 token 数（DeepSeek-V3 用约 1T token 验证）。只报告短训练 loss 的低精度论文，长训练中可能出现后期发散。
- **显存**（重计算策略、激活压缩、优化器状态量化）：看省下的显存换来多少额外计算，是否改变数值结果。
- **稳定性**（QK-Norm、QK-Clip、z-loss、新归一化）：看它是否只在特定结构（如 MLA）下才需要，以及是否改动了推理计算图。
- **调度和 scaling law**（WSD、batch size 调度）：看结论是否依赖特定的数据和模型规模区间。

## 动手练习

1. **验证 $\ln V$**：把代码 (a) 中 $V$ 改成 1000、`W` 的初始化乘 0.01，初始 loss 应接近 $\ln 1000=6.91$；把乘数改成 10，loss 会远大于 6.91。解释原因（logits 尺度过大时 softmax 接近 one-hot）。
2. **给 GELU 写手动反向**：在 (a) 的线性层后加一层 GELU，手写反向并与 autograd 对比。预期最大误差在 1e-15 量级以下（float64）。
3. **显存与序列长度**：在 (b) 中把 $T$ 从 256 改成 512（同时把 `TinyGPT` 的 `T` 参数改大）。预期激活接近翻倍以上（注意力部分随 $T^2$ 增长，但 `scaled_dot_product_attention` 在 MPS 上的保存策略会影响具体数字）；对照交互计算器的公式解释差距。
4. **BF16 主权重的后果**：在 (d) 中把模型转成 `bfloat16` 后用 AdamW 训练，学习率降到 1e-4。预期 loss 下降明显慢于 FP32 甚至停滞，原因见第 7.2 节的累加实验。

## 延伸阅读

- Andrej Karpathy, [micrograd](https://github.com/karpathy/micrograd) 及配套视频 Neural Networks: Zero to Hero 第一讲：标量版 autograd，100 行左右实现反向传播。
- Hugging Face, [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)：显存账本、重计算、梯度累积、混合精度一节写得最系统，也是 [08 篇](08-distributed-training.md) 的主要参考。
- Keller Jordan, [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/)
- Kimi Team, [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534)（第 2.1 节 MuonClip）
- DeepSeek-AI, [DeepSeek-V4 技术报告](https://arxiv.org/abs/2606.19348)（第 2.4 节 Muon、3.4.1 节 Muon 的 ZeRO 实现）
- Qwen Team, [On the Design of Qwen3.8-Next Architecture](https://arxiv.org/abs/2608.30320)（第 3.1 节优化器）
- DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)（第 3.3 节 FP8 训练）
- Micikevicius et al., [Mixed Precision Training](https://arxiv.org/abs/1710.03740)
- Korthikanti et al., [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)
- Loshchilov & Hutter, [Decoupled Weight Decay Regularization（AdamW）](https://arxiv.org/abs/1711.05101)
- Hu et al., [MiniCPM（WSD 调度）](https://arxiv.org/abs/2404.06395)
- Chowdhery et al., [PaLM](https://arxiv.org/abs/2204.02311)（z-loss）
- Kaplan et al., [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)；Hoffmann et al., [Chinchilla](https://arxiv.org/abs/2203.15556)
