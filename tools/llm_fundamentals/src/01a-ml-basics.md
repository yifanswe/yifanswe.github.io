---
title: 机器学习从零开始：参数、损失与梯度下降
desc: 从一条直线拟合讲到在浏览器里实时训练的两层神经网络：数据与标签、参数、MSE 与交叉熵、学习率、mini-batch、非线性、过拟合、嵌入表，最后落到"下一个 token 预测就是词表上的分类"。
date: 2026/12/26
---

## 这一篇解决什么问题

[上一篇](01-linear-algebra-refresher.md) 复习了点积、矩阵乘法、softmax 和梯度，但没有说这些东西拿来干什么。[第 2 篇](02-gpt-from-scratch.md) 一上来就说"模型的参数是随机初始化的，训练后变好"，[第 3 篇](03-training.md) 默认你知道损失、梯度下降、学习率、过拟合是什么。这一篇补中间这一段：从一个只有 2 个参数的模型出发，走到一个能把 token id 变成"下一个 token 概率"的模型。

读完你能：

- 说清"模型""参数""损失""训练"各自是什么张量、什么计算；
- 手写梯度下降拟合一条直线，解释学习率为什么有上限，并能算出这个上限；
- 用 PyTorch 训练一个两层神经网络（多层感知机，Multi-Layer Perceptron，MLP）给二维点分类，画出决策边界；
- 用训练集/验证集判断过拟合，知道权重衰减（weight decay）在做什么；
- 说明嵌入层（embedding）就是一张可训练的表，"下一个 token 预测"就是类别数 = 词表大小的分类问题。

**预计用时：** 全篇约 6 小时（阅读 2.5 + 动手 3.5）；两周核心路线只读其中一部分，见 [00 篇路线图](00-overview.md)。

讲解顺序参考了三份公开教程：Karpathy 的 [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) 第 1–3 讲（micrograd 和 makemore：先把训练拆成标量计算，再把语言模型讲成分类和负对数似然）；3Blue1Brown 的 [神经网络系列](https://www.3blue1brown.com/lessons/gradient-descent)（网络 = 一堆可调的权重和偏置，学习 = 在损失面上往下走）；d2l.ai 的 [线性回归](https://d2l.ai/chapter_linear-regression/index.html) 和 [MLP](https://d2l.ai/chapter_multilayer-perceptrons/mlp.html) 两章（先线性模型，再说明线性模型做不到什么，再加隐藏层和激活函数，最后讲泛化与权重衰减）。本篇按 d2l 的顺序展开，用 Karpathy 的方式落到语言模型。

完整代码：[01a_ml_basics.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/01a_ml_basics.py)。Apple Silicon Mac 上用 CPU 跑完约 14 秒（模型太小，`mps` 的 kernel 启动开销反而更慢，所以脚本默认 `cpu`）。下文所有数字都是它的真实输出。

## 1. "从数据中学习"具体是什么

传统编程：人写规则 $f$，输入 $x$，得到输出。机器学习：人只写出 $f$ 的**计算形式**（一个带若干未知数字的计算），再给一批输入和对应的正确输出，由程序自己把那些未知数字调好。

具体的名词：

- **输入（input）** $x$：一个张量。第 2 节是一个数；第 6 节是一个二维点 `[2]`；在 LLM 里是一串 token id `[T]`。
- **标签/目标（label / target）** $y$：这个输入对应的正确答案。回归任务里是一个实数；分类任务里是一个类别编号（整数）。LLM 里标签就是"下一个 token 的 id"，文本自带，不需要人工标注。
- **数据集（dataset）**：$N$ 对 $(x_i, y_i)$。批量处理时 $X$ 形状 `[N, ...]`，$y$ 形状 `[N]`。
- **模型（model）**：一个函数 $\hat y = f(x;\theta)$。分号后面的 $\theta$ 是**参数（parameters）**：一组数字，通常装在若干矩阵和向量里。$\hat y$（读作 y-hat）是模型的预测。
- **损失函数（loss function）** $\mathcal L(\theta)$：一个标量，衡量在整个数据集上 $\hat y$ 和 $y$ 差多少。
- **训练（training）**：找一组 $\theta$ 让 $\mathcal L$ 尽量小。方法几乎总是梯度下降。

"参数"在 PyTorch 代码里就是 `requires_grad=True` 的张量。一个 8B 模型有约 80 亿个这样的数字，分布在几百个矩阵里；本篇第一个模型只有 2 个。

## 2. 线性回归：2 个参数，手算梯度下降

### 2.1 数据和模型

生成 100 个点：$x$ 在 $[-1, 1]$ 均匀分布，$y = 3x + 2 + \text{噪声}$，噪声标准差 0.3。程序"不知道" 3 和 2，要从数据里学出来。

```
前 3 个样本 (x, y): [(0.274, 2.419), (-0.46, 0.198), (-0.918, -0.603)]
```

模型是一条直线：

$$\hat y_i = w x_i + b$$

$w$（权重，weight）和 $b$（偏置，bias）是两个标量参数；$x_i, \hat y_i$ 是第 $i$ 个样本的输入和预测。100 个样本一起算时 $x, \hat y$ 都是形状 `[100]` 的向量，$w x + b$ 靠广播完成。

### 2.2 损失：均方误差

**均方误差（Mean Squared Error，MSE）**：每个样本的误差平方，再对样本取平均。

$$\mathcal L(w, b) = \frac{1}{N}\sum_{i=1}^{N} (\hat y_i - y_i)^2 = \frac{1}{N}\sum_{i=1}^{N} (w x_i + b - y_i)^2$$

结果是一个标量。平方让正负误差都算成正的，大误差被放大，而且处处可导。

### 2.3 梯度

按 [01 篇第 6 节](01-linear-algebra-refresher.md) 的链式法则，令 $e_i = w x_i + b - y_i$（误差，`[N]`）：

$$\frac{\partial \mathcal L}{\partial w} = \frac{2}{N}\sum_i e_i x_i, \qquad \frac{\partial \mathcal L}{\partial b} = \frac{2}{N}\sum_i e_i$$

两个都是标量，和对应参数同形状。读法：如果误差 $e_i$ 普遍为负（预测偏小），$\partial\mathcal L/\partial b$ 为负，减去它就会把 $b$ 调大。

### 2.4 更新规则

**梯度下降（gradient descent）**：每一步把每个参数减去"学习率 × 它的梯度"。

$$w \leftarrow w - \eta \frac{\partial \mathcal L}{\partial w}, \qquad b \leftarrow b - \eta \frac{\partial \mathcal L}{\partial b}$$

$\eta$（eta）是**学习率（learning rate）**，一个人工选定的正数。这类不被训练、而是控制训练过程的数字叫超参数（hyperparameter）。

```python
w, b, lr = 0.0, 0.0, 0.5
for step in range(201):
    err = w * x + b - y                # [N]
    loss = (err ** 2).mean()           # 标量
    dw = 2 * (err * x).mean()          # 标量
    db = 2 * err.mean()
    w -= lr * dw
    b -= lr * db
```

```
step   0: w=0.0000 b=0.0000 loss=8.4836  dw=-2.6282 db=-4.5320
step   1: w=1.3141 b=2.2660 loss=1.1210  dw=-1.2001 db=0.2538
step   2: w=1.9141 b=2.1391 loss=0.5057  dw=-0.7724 db=0.1159
step  10: w=2.9512 b=1.9826 loss=0.0849  dw=-0.0212 db=0.0032
step  50: w=2.9804 b=1.9782 loss=0.0846  dw=-0.0000 db=0.0000
step 200: w=2.9804 b=1.9782 loss=0.0846  dw=-0.0000 db=-0.0000
最小二乘闭式解: w=2.9804 b=1.9782
```

逐步核对第一步：初始 $w=b=0$，预测全是 0，误差就是 $-y$，所以 `db = -2·mean(y) = -4.532`；更新后 $b = 0 - 0.5 \times (-4.532) = 2.266$，和第 1 行一致。

收敛后 loss 停在 0.0846 而不是 0：噪声方差是 $0.3^2 = 0.09$，任何直线都消不掉噪声。学到的 $w=2.98, b=1.98$ 不完全等于 3 和 2，也是噪声造成的；它和用最小二乘（least squares）公式直接解出的结果一致到 4 位小数。

线性回归有闭式解，为什么还用梯度下降？因为神经网络没有闭式解。梯度下降只要求"能算出损失对参数的梯度"，模型多复杂都适用。这一节是在最简单的情况下确认这套流程能找到最优解。

## 3. 学习率：太小、合适、太大

同样的数据，全量梯度下降 50 步，只改学习率：

```
lr=0.01: loss@0=8.484 @5=7.220 @49=2.118  w=1.029 b=1.402
lr=0.1 : loss@0=8.484 @5=1.890 @49=0.08621  w=2.919 b=1.987
lr=0.5 : loss@0=8.484 @5=0.113 @49=0.0846  w=2.980 b=1.978
lr=0.9 : loss@0=8.484 @5=0.954 @49=0.0846  w=2.980 b=1.978
lr=1.1 : loss@0=8.484 @5=47.313 @49=4.502e+09  w=-12284.905 b=-81146.424
```

`@k` 是已更新 k 次时的 loss（下标从 0 起，`@49` 即第 50 次更新之前）；`w`、`b` 是 50 次更新之后的值。

- 0.01：`@49` 时 loss 还有 2.1，只走了一小段。
- 0.5 最快；0.9 也收敛，但第 5 步的 loss 比 0.5 大，因为它在最小值两侧来回跳。
- 1.1：loss 每步变大，参数飞到 $-8 \times 10^4$，叫**发散（divergence）**。

上限从哪来。只看 $b$ 这一维：$\partial\mathcal L/\partial b = 2(b - b^*) + (\text{与 } w \text{ 有关的项})$，忽略后一项，更新变成 $b - b^* \leftarrow (1 - 2\eta)(b - b^*)$，$b^*$ 是最优值。离最优点的距离每步乘 $(1-2\eta)$：

- $0 < \eta < 0.5$：乘数在 $(0, 1)$，单调靠近；
- $0.5 < \eta < 1$：乘数在 $(-1, 0)$，每步跨过最优点但距离缩小；
- $\eta > 1$：$|1 - 2\eta| > 1$，距离每步放大。

这里的 2 是损失对 $b$ 的二阶导数，叫曲率（curvature）。一般规律：**学习率必须小于 2 / 最大曲率**。多个参数时，各方向曲率不同，学习率被曲率最大的方向卡住，曲率小的方向就走得很慢。下面的交互图就是这个情况：$w_2$ 方向曲率是 8，$w_1$ 方向是 1。

<div class="viz" id="viz-01a-gd"></div>

试一试：把 η 调到 0.2，预测路径会在 $w_2$ 方向来回折返但仍收敛；调到 0.26，预测发散，再看图核对。

把 η 拉到 0.125 以下，路径先沿陡峭的 $w_2$ 方向落到谷底，再沿平缓的 $w_1$ 方向慢慢挪；0.125–0.25 时 $w_2$ 在谷底两侧折返；超过 0.25 就发散。"各方向曲率不同导致单一学习率不好用"是 Adam、Muon 这些优化器要处理的问题，见 [第 3 篇](03-training.md)。

## 4. mini-batch SGD 与 epoch

全量梯度下降每走一步都要过一遍全部数据。LLM 的训练集是十几万亿 token，不可能每步都过一遍。做法是每步随机抽一小批：

- **mini-batch**：每步只用 $B$ 个样本算损失和梯度，$B$ 叫批大小（batch size）。这一批的平均梯度是全量梯度的一个有噪声的估计。
- **随机梯度下降（Stochastic Gradient Descent，SGD）**：用 mini-batch 梯度做梯度下降。
- **epoch**：把整个训练集完整过一遍。$N$ 个样本、批大小 $B$，一个 epoch 是 $N/B$ 步。

```python
for epoch in range(5):
    perm = rng.permutation(N)            # 每个 epoch 打乱顺序
    for i in range(0, N, bs):
        idx = perm[i:i + bs]             # [bs]
        err = w * x[idx] + b - y[idx]    # [bs]
        w -= lr * 2 * (err * x[idx]).mean()
        b -= lr * 2 * err.mean()
```

```
epoch 0: 已走 10 步  w=1.6807 b=1.9744 全量 loss=0.7221
epoch 1: 已走 20 步  w=2.3891 b=2.0505 全量 loss=0.2133
epoch 2: 已走 30 步  w=2.7084 b=2.0278 全量 loss=0.1123
epoch 3: 已走 40 步  w=2.8627 b=1.9924 全量 loss=0.0897
epoch 4: 已走 50 步  w=2.9231 b=1.9710 全量 loss=0.0860
```

50 步 mini-batch（batch=10，lr=0.1）后全量 loss 0.0860，和第 3 节 lr=0.1 的全量梯度下降 50 步（0.0862）几乎一样，但每步只算了 1/10 的数据。mini-batch 用一个精度稍差的梯度换来 10 倍少的计算。

LLM 预训练的数据大多只过一遍左右，所以训练长度通常按"步数"或"token 数"计，而不是 epoch；批大小也按 token 数计。

## 5. 分类：softmax + 交叉熵

回归的输出是一个实数。**分类（classification）**的输出是 $K$ 个类别中的一个。做法：

1. 模型对每个类别输出一个分数，共 $K$ 个，叫 **logits**，形状 `[K]`；
2. 用 softmax（[01 篇第 5 节](01-linear-algebra-refresher.md#softmax)）把 logits 变成概率 $p$，形状 `[K]`，和为 1；
3. 损失只看正确类别 $y$ 的概率：

$$\mathcal L = -\ln p_y$$

这叫**交叉熵损失（cross-entropy loss）**，在这种 one-hot 标签下也等于负对数似然（Negative Log-Likelihood，NLL）。$p_y$ 是标量，取值 $(0,1)$；$p_y \to 1$ 时损失 $\to 0$，$p_y \to 0$ 时损失 $\to \infty$。一个 batch 取平均。

分类不用 MSE 的原因：$-\ln p$ 对"把正确答案判成几乎不可能"惩罚极重，而且它和 softmax 合起来的梯度特别简单（见下）。

```
标签=0: p=0.6590  -ln p=0.4170  F.cross_entropy=0.4170
标签=1: p=0.2424  -ln p=1.4170  F.cross_entropy=1.4170
标签=2: p=0.0986  -ln p=2.3170  F.cross_entropy=2.3170
梯度 dL/dz（标签 0）: [-0.341, 0.2424, 0.0986]  = p - onehot: [-0.341, 0.2424, 0.0986]
均匀猜 3 类的损失 ln(3) = 1.0986
```

logits 是 `[2.0, 1.0, 0.1]`。三点：

- PyTorch 的 `F.cross_entropy` 直接接收 logits（内部做数值稳定的 log-softmax），结果和手算 $-\ln p_y$ 一致。
- 损失对 logits 的梯度就是 $p - \text{onehot}(y)$：正确类别的 logit 被往上推（梯度 $p_y - 1 < 0$），其他类别按各自概率往下压。推导在 [第 3 篇](03-training.md)。
- 模型对 $K$ 类给均匀分布时，损失是 $\ln K$。这是读训练曲线的第一个参照点：第 2 篇字符级 GPT 的 $V=65$，初始 loss 应在 $\ln 65 \approx 4.17$ 附近；config 中词表大小（`vocab_size`，含填充）为 151,936 的 Qwen3 初始约 $\ln 151936 \approx 11.9$。

## 6. 神经网络：线性层 + 非线性，再叠起来

### 6.1 线性层

把第 2 节的 $wx + b$ 推广到向量输入、向量输出：

$$h = x W^\top + b$$

$x$ 形状 `[B, d_in]`（B 个样本），$W$ 形状 `[d_out, d_in]`，$b$ 形状 `[d_out]`，$h$ 形状 `[B, d_out]`。PyTorch 的 `nn.Linear(d_in, d_out)` 就是这个计算，权重按 `[d_out, d_in]` 存。本系列其余文章统一用行向量写法 $y = xW$、$W$ 形状 `[in, out]`，即这里的 $W^\top$（约定见 [01 篇第 2 节](01-linear-algebra-refresher.md)）。参数个数 $d_{out} \cdot d_{in} + d_{out}$。

用它做 $K$ 类分类：`nn.Linear(d_in, K)` 输出 logits，再接交叉熵。这叫 softmax 回归（softmax regression），是最简单的分类模型。

### 6.2 两个线性层叠起来没有用

（这里为了少写转置，把权重直接存成 `[in, out]` 形状，写成 $xW$；它就是 6.1 节 $xW^\top$ 里的 $W^\top$，数学上没有区别。）

直接叠两个线性层：$(xW_1 + b_1)W_2 + b_2 = x(W_1W_2) + (b_1W_2 + b_2)$。$W_1W_2$ 还是一个矩阵，$b_1W_2 + b_2$ 还是一个向量，所以两层等价于一层。数值核对（$x$ `[4,2]`，$W_1$ `[2,8]`，$W_2$ `[8,3]`）：

```
两层线性 vs 合并后单层，最大差: 1.9073486328125e-06
中间加 ReLU 后与单层最大差: 13.0475
```

$2\times10^{-6}$ 是 float32 舍入误差，两者相同。叠多少层线性层，能表示的函数集合都不变。

### 6.3 加非线性

在两层之间逐元素套一个非线性函数，叫**激活函数（activation function）**。最常用的是 ReLU（Rectified Linear Unit）：$\text{ReLU}(a) = \max(0, a)$。

$$\text{logits} = \text{ReLU}(x W_1^\top + b_1)\, W_2^\top + b_2$$

| 张量 | 形状 | 含义 |
|---|---|---|
| $x$ | `[B, 2]` | 输入：二维点 |
| $W_1, b_1$ | `[H, 2]`, `[H]` | 第一层参数，$H$ 是隐藏维度（hidden size） |
| $\text{ReLU}(\cdot)$ | `[B, H]` | 隐藏层激活（hidden activations） |
| $W_2, b_2$ | `[K, H]`, `[K]` | 第二层参数 |
| logits | `[B, K]` | 每个类别的分数 |

ReLU 把负数截成 0，上面的"两个矩阵合并"就不再成立（差 13.05）。每个隐藏单元 $j$ 在输入平面上画一条直线 $W_1[j]\cdot x + b_1[j] = 0$，一侧输出 0、另一侧线性增长；第二层把 $H$ 个这样的分段线性函数加权求和，所以决策边界由许多直线段拼成，$H$ 越大，能拼出的形状越复杂。这就是 MLP。

[第 2 篇](02-gpt-from-scratch.md) 里每个 Transformer 层的 MLP 子模块也是这个结构（升维、激活、降维），激活函数换成了 SwiGLU，宽度是几千到几万。

### 6.4 实验：两个半月

生成 1000 个二维点，排成两个互相咬合的半月，两类各一半；随机取 800 个训练、200 个验证（验证集的作用见第 8 节）。对比两个模型：

- `nn.Linear(2, 2)`：6 个参数，决策边界只能是直线；
- `Linear(2, 32) → ReLU → Linear(32, 2)`：162 个参数。

```python
model = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 2))
opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
for step in range(1000):
    idx = torch.randint(0, 800, (64,))           # [64]
    logits = model(Xtr[idx])                     # [64, 2]
    loss = F.cross_entropy(logits, ytr[idx])     # 标量
    opt.zero_grad()
    loss.backward()
    opt.step()
```

```
线性模型（参数 6 个）:
  step    0: train loss=0.6894 acc=0.663 | val loss=0.7322 acc=0.605
  step  500: train loss=0.2705 acc=0.865 | val loss=0.3184 acc=0.835
  step 1000: train loss=0.2716 acc=0.869 | val loss=0.3172 acc=0.830
MLP 2→32→2（参数 162 个）:
  step    0: train loss=0.8071 acc=0.496 | val loss=0.7692 acc=0.515
  step  250: train loss=0.0424 acc=0.986 | val loss=0.0410 acc=0.990
  step 1000: train loss=0.0209 acc=0.993 | val loss=0.0193 acc=0.990
```

两类时初始 loss 应约为 $\ln 2 = 0.693$，两个模型的第 0 步都在附近。线性模型停在验证准确率 83%，再训也不会更好，因为最好的直线就只能分到这个程度。MLP 到 99%。

![线性模型与 MLP 的决策边界](/llm-fundamentals/assets/01a-decision-boundary.png)

右图的边界由几段直线组成，是 32 个 ReLU 单元的分段线性函数拼出来的。

下面的交互图在浏览器里用纯 JS 实时训练同样结构的 MLP（200 个点，全量梯度下降，手写反向传播）。把 H 拉到 0 就是线性模型；H=1、2、3 时可以数出边界有几段；学习率调到接近 1 时 loss 会抖动。

<div class="viz" id="viz-01a-mlp"></div>
<script src="/llm-fundamentals/assets/01a-ml-basics.js"></script>

试一试：把 H 调到 0，预测决策边界变成一条直线、loss 降到某个值后不再下降；再调到 2，预测边界最多由几段直线拼成、明显弯折，再看图核对。

## 7. autograd：`loss.backward()` 和 `optimizer.step()` 在做什么

第 2 节手写了 `dw`、`db`。MLP 有 4 个参数张量，GPT 有几百个，手写不现实。PyTorch 的做法：

1. **前向**时，每个涉及 `requires_grad=True` 张量的运算都被记录下来，形成一张计算图（computational graph）：节点是张量，边记录"这个张量由哪些张量经过什么运算得到"。
2. **`loss.backward()`**：从标量 `loss` 出发沿图反向，对每个运算套用它的局部导数，按链式法则相乘累加，最后把 $\partial \mathcal L/\partial p$ 写进每个参数的 `p.grad`。`p.grad` 和 `p` 形状完全相同。
3. **`opt.step()`**：对每个参数执行更新规则。纯 SGD 就是 `p -= lr * p.grad`；上面代码用的 `momentum=0.9` 会额外保存一份动量（每步把旧值乘 0.9 再加上新梯度），并沿动量方向更新。
4. **`opt.zero_grad()`**：清空 `.grad`。PyTorch 默认把梯度**累加**进 `.grad` 而不是覆盖，不清空就会混入上一步的梯度。这个累加行为在大模型里被有意利用，叫梯度累积（gradient accumulation），见第 3 篇。

Karpathy 的 [micrograd](https://github.com/karpathy/micrograd) 用约 100 行 Python 在标量上实现了第 1–2 步，并在同样的两个半月数据上训练了 MLP。想看反向传播在每个节点上具体乘了什么，他的第 1 讲视频最直接。[第 3 篇](03-training.md) 会手写线性层 + 交叉熵的反向传播并与 autograd 逐元素对上，再讲 AdamW、Muon 等优化器和梯度占的显存。

## 8. 训练集、验证集、过拟合

训练的目标是"在没见过的数据上表现好"，叫**泛化（generalization）**；训练数据上 loss 低只是手段。所以要留出一部分数据不参与训练、只用来评估，叫**验证集（validation set）**。

**过拟合（overfitting）**：训练 loss 继续下降，验证 loss 却上升，说明模型在记训练集里的噪声。通常发生在参数多、数据少时。

实验：只给 40 个训练样本，噪声加大到 0.35；验证集 1000 个。三个模型各训练 3000 步：

- 大模型 `2→512→ReLU→512→ReLU→2`，265,218 个参数；
- 同一大模型加权重衰减 `weight_decay=1e-2`；
- 小模型 `2→8→2`，42 个参数。

```
参数个数: 265218
  step    0: train loss=0.6777 acc=0.500 | val loss=0.6818 acc=0.501
  step  500: train loss=0.1225 acc=0.950 | val loss=1.0852 acc=0.821
  step 1000: train loss=0.0728 acc=0.975 | val loss=1.5029 acc=0.804
  step 3000: train loss=0.0400 acc=0.975 | val loss=2.5544 acc=0.793
同一模型 + weight_decay=1e-2:
  step 3000: train loss=0.2622 acc=0.900 | val loss=0.4648 acc=0.806
小模型 2→8→2（参数 42 个）:
  step 3000: train loss=0.1727 acc=0.925 | val loss=0.6186 acc=0.833
大模型验证 loss 最低出现在 step 100: 0.5584（最终 2.5544）
```

![40 个训练样本下的训练/验证 loss](/llm-fundamentals/assets/01a-overfit.png)

读法：

- 大模型的训练 loss 从 0.68 一路降到 0.04，验证 loss 在第 100 步最低（0.56），之后升到 2.55；验证准确率从 82% 降到 79%。它为少数几个被噪声推到对面的训练点画出了专门的小区域，这些区域在新数据上是错的，而且模型对这些错误给出了很高的置信度。交叉熵对"自信地错"惩罚很重，所以验证 loss 涨得比准确率掉得快得多。
- 只看训练 loss 发现不了这个问题。任何训练都要看验证 loss。
- 在验证 loss 最低处停止训练，叫早停（early stopping）。

**正则化（regularization）**：降低模型拟合噪声能力的手段的统称。本例两种：

- **权重衰减（weight decay）**：每步额外把参数往 0 拉一点，对 SGD 等价于在损失上加 $\frac{\lambda}{2} \sum \theta^2$（$\lambda$ 就是 `weight_decay`）。要画出尖锐的小区域，需要大的参数值；压住参数大小，这种能力就受限。效果：训练 loss 停在 0.26，验证 loss 0.46，是三个模型里最低的。
- **用更小的模型**：42 个参数的小模型验证准确率 83.3%，三者最高；验证 loss 0.62。

40 个点、噪声 0.35 时，三者验证准确率都在 80% 出头：两类数据本身大量重叠，没有模型能做到 99%。正则化在这里改善的主要是"错的时候别太自信"。

对 LLM：预训练 token 数远大于参数量且很少重复，验证 loss 通常和训练 loss 一起下降，经典意义的过拟合不是主要问题；但在小数据上微调（[第 15 篇](15-post-training-rl.md)），或同一批数据重复多个 epoch 时，会出现同样的现象。

## 9. 嵌入：一张可学习的表

到目前为止输入都是实数向量。token 是整数 id，整数大小没有意义（id 5 和 id 6 没有"更接近"的关系），不能直接作为数值喂给线性层。

**嵌入（embedding）**：一个参数矩阵 $W_{\text{emb}}$，形状 `[V, D]`，$V$ 是类别数（词表大小），$D$ 是向量维度。id 为 $i$ 的输入取第 $i$ 行。

取第 $i$ 行等于用 one-hot 向量（第 $i$ 位为 1、其余为 0，形状 `[V]`）乘 $W_{\text{emb}}$：

```python
emb = nn.Embedding(V, d)                 # weight: [6, 4]
ids = torch.tensor([3, 1, 3])            # [3]
look = emb(ids)                          # [3, 4]
onehot = F.one_hot(ids, V).float()       # [3, 6]
(look - onehot @ emb.weight).abs().max()
look.sum().backward()
```

```
查表与 one-hot@W 最大差: 0.0
每一行梯度是否非零: [False, True, False, True, False, False]   第 3 行梯度: [2.0, 2.0, 2.0, 2.0]
```

所以嵌入层就是"输入是 one-hot 的、没有偏置的线性层"，实现成查表以省掉 $V$ 维的乘法。梯度也对得上：只有出现过的 id（1 和 3）对应的行有梯度；id 3 出现两次，梯度累加成 2。训练开始时每行是随机数；训练后，在任务里作用相近的 token 会得到相近的行向量，这是训练的结果。

[第 2 篇](02-gpt-from-scratch.md) 的第一层 `self.tok = nn.Embedding(V, d)` 就是这个。Qwen3-8B 的这张表是 `[151936, 4096]`，约 6.2 亿个参数。

## 10. 下一个 token 预测 = 词表上的分类

把前面的东西拼起来：

- 输入：当前 token 的 id；
- 标签：下一个 token 的 id；
- 模型：嵌入 `[V, d]` → 线性层 `[d] → [V]`，输出 $V$ 个 logits；
- 损失：交叉熵，类别数 $K = V$。

这是最简单的语言模型，叫二元模型（bigram model）：只看前一个 token。数据是一句短文本重复 20 遍，按字符切成 token，相邻两个字符组成一个 (输入, 标签) 对：

```python
xs, ys = data[:-1], data[1:]                               # 都是 [L-1]，ys 是 xs 错开一位
model = nn.Sequential(nn.Embedding(V, 16), nn.Linear(16, V))  # [B] -> [B,16] -> [B,V]
logits = model(xs)                                          # [L-1, V]
loss = F.cross_entropy(logits, ys)
```

```
词表大小 V=12，样本数 899，均匀猜测的损失 ln(V)=2.4849
  step   0: loss=2.7651
  step  50: loss=0.8089
  step 100: loss=0.8086
  step 300: loss=0.8085
计数法 bigram 的最优损失: 0.8085
'l' 之后的 top-3: [('d', 0.333), ('l', 0.333), ('o', 0.333)]
```

- 初始 loss 2.77，比 $\ln 12 = 2.48$ 略高，因为随机初始化的 logits 不完全均匀。
- 训练后 0.8085，和"直接数每个字符后面跟每个字符的频率"算出的最优值相同。只看前一个字符时，这就是能达到的最好结果。
- 文本里 `l` 后面跟过 `d`（world）、`l`（hello 的第一个 l 后面）、`o`（hello），各占 1/3，模型学到的就是这个条件频率。

GPT 和这个模型的区别在中间：它不只看前一个 token，而是用注意力层看前面所有 token，用 MLP 层做非线性变换，叠几十层。输入（token id → 嵌入）、输出（$V$ 个 logits）、损失（交叉熵）、训练循环（`backward` + `step`）都和这里一样。Karpathy 的 makemore 系列就是从这个 bigram 模型出发，一步步加到 Transformer。

<div class="callout prod"><strong>生产中怎么做：</strong>这一篇的每一项在 2026 年的 LLM 训练里都有对应，只是规模不同。<br>
- 任务：预训练就是第 10 节的下一个 token 预测 + 交叉熵，对 batch 里每个位置取平均；后训练的 SFT 也是同一个损失，通常只对回答部分的 token 计算。<br>
- 优化器：不用纯 SGD，用 AdamW（按每个参数的梯度历史缩放步长，缓解第 3 节的曲率不均）或 Muon（DeepSeek-V4、Kimi K2 技术报告采用）。学习率不是常数：<a href="https://arxiv.org/abs/2507.20534">Kimi K2 技术报告</a> 自述先 500 步升温（warmup），在 2e-4 保持 10T token，最后 5.5T token 余弦衰减到 2e-5，全程权重衰减 0.1，全局批大小 6700 万 token。<br>
- 批大小：按 token 计；一个 batch 放不进显存时，把多个小 batch 的梯度累加后再 step（梯度累积），这正是 `.grad` 默认累加的用处。<br>
- 验证：留出验证集看验证 loss，另外跑下游评测集。<br>
- 正则化：主要手段仍是权重衰减（上面的 0.1），由优化器直接施加在参数上，而不是加进损失。<br>
- 嵌入表：词表十几万、维度几千，是最大的单个参数矩阵之一；输出头（LM head，代码里叫 lm_head）权重形状 `[V, d]`。<a href="https://arxiv.org/abs/2505.09388">Qwen3 技术报告</a> 表 1：0.6B/1.7B/4B 让 lm_head 与嵌入表共享权重（tie embedding），8B 及以上不共享。<br>
具体数字和实现见 <a href="/llm-fundamentals/training/">第 3 篇</a>。</div>

## 读论文时怎么定位

这一篇的概念在论文里通常作为默认设定出现。读到下面这些表述时可以直接对应：

- **"standard next-token prediction / language modeling objective"**：第 10 节的交叉熵。看到"auxiliary loss"（辅助损失）时，问它加在哪、权重多少、为什么需要它——MoE 的负载均衡损失（[第 9 篇](09-mixture-of-experts.md)）就是一例。
- **"loss spike / training instability / divergence"**：第 3 节学习率超过 2/曲率时的现象在大模型上的对应。改进论文常改优化器、归一化或初始化来抑制它，代价是额外计算或新的超参数。
- **"validation perplexity"**：困惑度（perplexity）= $e^{\text{交叉熵}}$。交叉熵 0.8085 对应困惑度 2.24，即平均相当于在 2.24 个等可能选项里猜。比较两篇论文的 perplexity 前先确认分词器相同，否则不可比（$V$ 不同，$\ln V$ 基线就不同，每个 token 覆盖的文本量也不同）。
- **"with X% fewer parameters, matches the baseline"**：先问是在训练 loss、验证 loss 还是下游任务上持平；第 8 节说明这几个指标可以走向不同方向。

## 动手练习

参考解答的完整代码：[solutions/01a_exercises.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/solutions/01a_exercises.py)（4 个练习，CPU 约 9 秒，不写文件）。数据和随机种子与主脚本相同，所以数字可以精确复现；改了种子的话允许 ±10% 的差异。

**练习 1：学习率上限。** 在第 3 节代码里把学习率设成 0.95、1.0、1.05，各跑 50 步，并计算 $\frac{2}{N}A^\top A$ 的最大特征值（$A$ 是代码里的 `[N, 2]` 矩阵 `[x, 1]`，这个 `[2, 2]` 矩阵就是 MSE 对 $(w, b)$ 的二阶导数矩阵）。**预期：**最大特征值 2.029，所以上限是 $2/2.029 = 0.986$，比只看 $b$ 一维时的 1.0 略低（$w$ 和 $b$ 两个方向耦合）。实测 `@49` 的 loss（与第 3 节表格同一下标，即第 50 次更新之前）：0.95 → 0.0884（收敛，仍在振荡），1.0 → 98.83（缓慢发散），1.05 → $9.91\times10^5$。

<details markdown="1"><summary>参考解答</summary>

```python
A = np.stack([x, np.ones(N)], 1)       # [N, 2]
Hs = 2 / N * A.T @ A                   # [2, 2]
lam = np.linalg.eigvalsh(Hs).max()
```

```
最大特征值 2.0292，上限 2/λ = 0.9856
lr=0.95: loss@49=0.08838  loss@50=0.08786
lr=1.0: loss@49=98.83  loss@50=104.7
lr=1.05: loss@49=9.908e+05  loss@50=1.267e+06
```

1.0 已超过上限 0.9856，所以缓慢发散：沿最大特征方向每步乘 $|1 - 1.0 \times 2.029| = 1.029$，`@49 → @50` 的比值 104.7/98.83 ≈ 1.06 ≈ 1.029²（loss 是距离的平方）。注意别把 `@50`（第 50 次更新之后）和 `@49` 混淆，差一步在发散时就差 6%–28%。

</details>

**练习 2：去掉非线性。** 把第 6 节 MLP 的 `nn.ReLU()` 删掉，重新训练。**预期：**验证准确率回到线性模型的水平，实测 0.835（线性模型 0.830，±0.02），验证 loss 0.3208（线性模型 0.3172）；参数从 6 个变成 162 个没有帮助。在交互图里把 H 拉到 0 可以看到同样结果。

<details markdown="1"><summary>参考解答</summary>

```python
net = nn.Sequential(nn.Linear(2, 32), nn.Linear(32, 2))   # 162 个参数，但仍是线性函数
```

```
无 ReLU 的 2→32→2（162 参数）: val loss=0.3208 acc=0.835
```

原因见 6.2 节：两个线性层可以合并成一个 `[2, 2]` 矩阵加偏置，能表示的函数和 `nn.Linear(2, 2)` 完全相同，决策边界仍是直线。

</details>

**练习 3：数据量对过拟合的影响。** 把第 8 节训练样本数从 40 改成 400、4000，大模型不变（同样 3000 步、lr=0.05、batch 40）。**预期：**（最终验证 loss − 训练 loss 的差；验证 loss 在第几步最低、之后回升多少）：

| 训练样本 | 最终 train / val loss | 差 | val 最低出现在 | 之后回升 | val 准确率 |
|---|---|---|---|---|---|
| 40 | 0.0400 / 2.5544 | 2.51 | step 100（0.5584） | +2.00 | 0.793 |
| 400 | 0.2210 / 0.3747 | 0.15 | step 250（0.3156） | +0.06 | 0.867 |
| 4000 | 0.2920 / 0.2693 | −0.02 | step 850（0.2493） | +0.02 | 0.884 |

改种子后数字会变，但趋势应一致：差距从 2.5 量级降到 0.1 量级再到约 0，最低点越来越晚、回升越来越小。

<details markdown="1"><summary>参考解答</summary>

只改 `make_moons(n, 0.35, g2)` 的 n，其余与主脚本相同（40 样本那一行与第 8 节输出逐位一致，可作为复现检查）。真实输出：

```
n=   40: 最终 train=0.0400 val=2.5544 差=2.5145 val acc=0.793 | val 最低 step 100: 0.5584，之后回升 1.9960
n=  400: 最终 train=0.2210 val=0.3747 差=0.1537 val acc=0.867 | val 最低 step 250: 0.3156，之后回升 0.0591
n= 4000: 最终 train=0.2920 val=0.2693 差=-0.0227 val acc=0.884 | val 最低 step 850: 0.2493，之后回升 0.0200
```

4000 个样本时训练 loss 反而略高于验证 loss：26 万参数已经记不住 4000 个带噪声的点，训练集上也只能学到真实边界。噪声 0.35 下两类大量重叠，所以准确率上限在 0.88 附近，不会到 0.99。

</details>

**练习 4：初始 loss 自检。** 第 10 节把文本换成第 2 篇的 `code/data/tinyshakespeare.txt`，先不训练，打印初始 loss，再训练并用计数法算最优值。**预期：**$V=65$，初始 loss 4.33（$\ln 65 = 4.17$，略高，±0.2）；计数法 bigram 最优损失 2.4526（精确）；Adam lr=0.05、每步随机 8192 个位置训练 300 步后全量 loss 2.47（与最优差 < 0.05）。如果初始 loss 远大于 $\ln V$，通常是输出层初始化过大。

<details markdown="1"><summary>参考解答</summary>

全文约 111 万字符，一次全量前向也能跑，但每步随机取 8192 个位置更快。

```
V=65  ln V=4.1744  初始全量 loss=4.3317
训练 300 步后全量 loss=2.4726
计数法 bigram 最优损失: 2.4526
```

</details>

## 自检：你现在应该能

- 写出 MSE 对 $(w, b)$ 的梯度和一步梯度下降，并从数据算出学习率上限（本例 0.986）。
- 说出 $K$ 类分类的初始 loss 应约为 $\ln K$，并用它检查 Qwen3 的初始 loss（约 11.9）。
- 解释为什么两个线性层不加激活函数等于一个线性层。
- 看一组 train/val loss 曲线，判断是否过拟合、在哪一步早停。
- 说明 `nn.Embedding` 等于 one-hot 乘矩阵，以及只有出现过的 id 的行有梯度。

## 延伸阅读

- Andrej Karpathy，[Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html)：第 1 讲 [building micrograd](https://youtu.be/VMj-3S1tku0)（标量自动求导 + 两个半月分类），第 2 讲 [building makemore](https://youtu.be/PaCmpygFfXo)（bigram 语言模型、负对数似然），第 3 讲 [makemore Part 2: MLP](https://youtu.be/TCH_1BHY58I)（嵌入、学习率调参、train/dev/test 划分、过拟合）。代码：[micrograd](https://github.com/karpathy/micrograd)。
- 3Blue1Brown 神经网络系列，[Gradient descent, how neural networks learn](https://www.3blue1brown.com/lessons/gradient-descent)，以及同系列前后两章（网络结构、反向传播）。
- Dive into Deep Learning：[第 3 章 线性回归](https://d2l.ai/chapter_linear-regression/index.html)（含 3.6 泛化、3.7 权重衰减），[4.1 多层感知机](https://d2l.ai/chapter_multilayer-perceptrons/mlp.html)（含线性模型无法分开 XOR 的证明）。
- PyTorch 文档：[`torch.nn.CrossEntropyLoss`](https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)、[`torch.nn.Embedding`](https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html)、[Autograd mechanics](https://pytorch.org/docs/stable/notes/autograd.html)。
