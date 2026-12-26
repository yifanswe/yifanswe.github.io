---
title: 从零写一个 GPT：注意力、MLP、残差与归一化
desc: 用 250 行 PyTorch 写一个现代结构的小 GPT（RMSNorm、pre-norm、SwiGLU、手写因果注意力），在 Mac 上 5 分钟训练完，逐个张量讲清 shape。
date: 2026/12/26
---

**这一篇解决什么问题：** 把"大模型"拆成能数清每个参数的零件。读完你能：

- 说出一个 token 从整数 id 到下一个 token 的概率分布，中间每一步张量的 shape；
- 手写因果注意力，并和 PyTorch 官方实现对到 1e-7；
- 用公式算出一个模型的参数量，和代码、和 Qwen3-8B / Llama-3.1-8B 的 `config.json` 对上；
- 在 Mac 上训练一个 182 万参数的字符级 GPT，看懂 loss 曲线和生成结果。

**预计用时：** 阅读 4 小时 + 动手 6 小时（跑代码、做练习、改结构）。

**前置：** [线性代数速回](01-linear-algebra-refresher.md)（矩阵乘法、shape 规则）和[机器学习基础](01a-ml-basics.md)（参数、损失、梯度下降）。本篇只讲"前向计算算什么"；损失和优化器的细节在[第 03 篇](03-training.md)。

讲解顺序参考了 Karpathy 的 [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) 和 [nanoGPT](https://github.com/karpathy/nanoGPT)：先数据和分词，再一个最小可训练模型，再逐层加注意力、多头、MLP、残差、归一化。不同之处是本篇直接写 2026 年开源模型的主线结构（RMSNorm + pre-norm + SwiGLU），不先写 GPT-2 的 LayerNorm + GELU 再改。

完整代码：[llm-fundamentals/code/02_gpt.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/02_gpt.py)，数据 `code/data/tinyshakespeare.txt`（莎士比亚作品选，约 1.1 MB，来自 [karpathy/char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)）。

## 1. 整体：模型就是一个函数

语言模型（Language Model）做的事情只有一件：给定前面的 token 序列，输出下一个 token 在整个词表上的概率分布。生成文本就是反复"算分布 → 抽一个 token → 接到末尾"。

一次前向计算的输入和输出：

- 输入 `idx`：整数张量，shape `[B, T]`。B 是批大小（batch size），T 是序列长度。
- 输出 `logits`：浮点张量，shape `[B, T, V]`。V 是词表大小（vocabulary size）。`logits[b, t, :]` 经过 softmax 就是"看到第 0..t 个 token 后，第 t+1 个 token 的分布"。

所以一条长度 T 的序列一次给出 T 个预测，T 个位置同时训练。这是 GPT 训练效率高的直接原因。

中间是 L 个结构完全相同的 Transformer 块（block）叠起来。下面的交互图给出整条路径和每一步的 shape，可以切换到真实模型的配置看数字。

<div class="viz" id="viz-02-block"></div>
<script src="/llm-fundamentals/assets/02-block-diagram.js"></script>

接下来按数据流从上到下讲。

## 2. 分词：文本变整数

神经网络只能处理数字，第一步把文本切成 token，每个 token 映射成一个整数 id。

**本篇实验用字符级分词（character-level tokenization）**：每个不同字符是一个 token。tiny Shakespeare 里一共 65 个不同字符，V = 65。

```python
chars = sorted(set(text))          # 65 个字符
stoi = {c: i for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
```

**生产模型用字节级 BPE（Byte Pair Encoding，字节对编码）**。思路：从 256 个字节出发，统计训练语料里最常相邻出现的一对 token，把它合并成一个新 token，重复直到词表达到目标大小。结果是常见词（" the"）是一个 token，罕见词拆成几段，任何字节串都能编码、不会有"未知字符"。

为什么不用字符级：同样一段文本，字符级的序列长很多（英文大约每个 BPE token 对应 3–4 个字符），注意力的计算量随 T 平方增长，KV 缓存随 T 线性增长。词表大则嵌入表和输出头变大。2025–2026 年主流开源模型的词表大小（来自各自 `config.json` 或技术报告）：

| 模型 | 词表大小 V | 来源 |
|---|---|---|
| DeepSeek-V4 | 129,280（约 128K） | [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json) 的 `vocab_size`；[技术报告](https://arxiv.org/abs/2606.19348) 4.1 节："still remain the vocabulary size to be 128K" |
| Qwen3-8B | 151,936（config 的 `vocab_size`，含填充；报告里实际 token 数为 151,669） | [config.json](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) |
| Llama-3.1-8B（小型参照） | 128,256 | [config.json](https://huggingface.co/unsloth/Meta-Llama-3.1-8B/blob/main/config.json) |

本篇不实现 BPE。想动手可以看 Karpathy 的 [minbpe](https://github.com/karpathy/minbpe)。

## 3. 嵌入：整数变向量

整数 id 本身没有"大小"意义（id 5 不比 id 3 "大"），要先查表变成向量。

**词嵌入（token embedding）**是一个可学习的矩阵 $E$，shape `[V, d]`。d 是模型宽度（hidden size / d_model）。第 i 行就是 id 为 i 的 token 的向量。查表 `E[idx]` 等价于用 one-hot 向量（V 维、只有第 i 位是 1、其余全是 0）乘 $E$，但实现上就是取行。

**位置嵌入（position embedding）**：注意力本身不区分顺序（后面会看到，它只算两两点积），所以要把"第几个位置"的信息加进去。本篇用最简单的可学习绝对位置嵌入，矩阵 $P$ 的 shape `[T_max, d]`：

```python
x = self.tok(idx) + self.pos(torch.arange(T))   # [B, T, d] + [T, d] -> [B, T, d]（广播）
```

生产模型（Qwen3、Llama-3、DeepSeek-V4）不用这种加法式位置嵌入，而是在注意力里对 q、k 做旋转位置编码（Rotary Position Embedding，RoPE），没有位置参数，并能外推到更长上下文。原理在[第 10 篇](10-positional-encoding-long-context.md)。本篇选绝对位置嵌入只是为了让代码短；它不影响后面所有模块。

从这里开始，每个位置都是一个 d 维向量。整个模型的主干就是一条 shape 始终为 `[B, T, d]` 的数据通路，叫**残差流（residual stream）**。每个 block 读它、算点东西、再加回去。

## 4. 自注意力：位置之间交换信息

到目前为止，每个位置的向量只知道自己是哪个 token。要预测下一个 token，位置 t 必须读到前面位置的信息。**自注意力（self-attention）**就是做这件事的模块：每个位置输出前面所有位置的向量的加权平均，权重由内容决定。

### 4.1 一步一步算（单头）

记一个 block 的输入为 $X$，shape `[T, d]`（先忽略 batch）。

**① 三个投影。** 用三个可学习矩阵 $W_Q, W_K, W_V$（shape 都是 `[d, d]`）得到：

$$Q = XW_Q,\quad K = XW_K,\quad V = XW_V$$

$Q, K, V$ 的 shape 都是 `[T, d]`。第 i 行 $q_i$ 叫查询（query），表示"位置 i 想找什么"；$k_j$ 叫键（key），表示"位置 j 能提供什么"；$v_j$ 叫值（value），是位置 j 真正被读走的内容。三者从同一个 $X$ 线性变换得到，区别只在各自的矩阵是分开学习的。

**② 打分。** 每对位置的匹配程度用点积衡量：

$$S = QK^\top$$

$S$ 的 shape 是 `[T, T]`，$S_{ij} = q_i \cdot k_j$。这一步计算量是 $T^2 d$，就是"注意力随序列长度平方增长"的来源。

**③ 缩放。** 除以 $\sqrt{d_h}$（$d_h$ 是每个头的维度，单头时等于 d）。原因见 4.2。

**④ 因果掩码（causal mask）。** 位置 i 预测的是第 i+1 个 token，它不能看到 i 之后的位置，否则训练时等于直接看答案。做法是把 $j > i$ 的分数设为 $-\infty$：

$$S'_{ij} = \begin{cases} S_{ij}/\sqrt{d_h} & j \le i \\ -\infty & j > i \end{cases}$$

**⑤ softmax。** 每一行做 softmax，变成非负且和为 1 的权重 $A$（shape `[T, T]`）：

$$A_{ij} = \frac{e^{S'_{ij}}}{\sum_{j'} e^{S'_{ij'}}}$$

$e^{-\infty}=0$，所以被掩掉的位置权重恰好为 0。

**⑥ 加权求和。**

$$O = AV$$

$O$ 的 shape `[T, d]`。$o_i = \sum_{j \le i} A_{ij} v_j$，就是前 i+1 个位置的 v 的加权平均。

下面的交互图用 5 个 token、d=4 的小例子把这六步的每个矩阵都画出来。可以取消"除以 √d"，对比第 ⑤ 步的权重分布。

<div class="viz" id="viz-02-attn"></div>
<script src="/llm-fundamentals/assets/02-attention-stepper.js"></script>

代码就是这六步：

```python
def attention_by_hand(q, k, v, scale=True):
    """q,k,v: [B, H, T, hd] -> [B, H, T, hd]"""
    T, hd = q.shape[-2], q.shape[-1]
    scores = q @ k.transpose(-2, -1)                 # [B, H, T, T]
    if scale:
        scores = scores / math.sqrt(hd)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), 1)  # 上三角 = 未来
    scores = scores.masked_fill(mask, float("-inf"))
    w = scores.softmax(dim=-1)                       # 每行和为 1
    return w @ v                                     # [B, H, T, hd]
```

PyTorch 提供同样语义的 `torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)`（[文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)），在 GPU 上会分派到 FlashAttention 等融合内核。脚本启动时用随机输入对比两者，本机 MPS 上的真实输出：

```
手写注意力 vs F.scaled_dot_product_attention: max|diff| = 2.38e-07
```

差异在 float32 舍入误差量级，说明手写版本语义正确。生产中永远用融合内核，因为手写版会把 `[B, H, T, T]` 的分数矩阵完整写进显存；[第 06 篇](06-flashattention.md)讲怎么避免。

### 4.2 为什么除以 √d

假设 q、k 的每个分量独立、均值 0、方差 1。点积 $q\cdot k = \sum_{m=1}^{d_h} q_m k_m$ 是 $d_h$ 个方差为 1 的项之和，方差为 $d_h$，标准差 $\sqrt{d_h}$。$d_h=128$ 时，分数的典型幅度约 11；softmax 对 11 和 0 的输出比是 $e^{11}\approx 6\times10^4$，几乎是 one-hot。这时 softmax 的梯度接近 0，模型学不动。除以 $\sqrt{d_h}$ 把分数的方差拉回 1。这是 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) 3.2.1 节给出的理由。

在我们的小模型里（$d_h=32$，初始化标准差 0.02），初始分数本来就很小，去掉缩放在短训练中不一定变差——见练习 3 的真实结果。头维度越大、训练越长，缩放越重要。2026 年的模型还会在 q、k 上再加一层 RMSNorm（QK-Norm）进一步限制分数大小：DeepSeek-V4 报告写明对每个头的 query 和压缩后的 KV 条目做 RMSNorm，"avoids exploding attention logits"。

### 4.3 多头注意力：拆头和合头

单头注意力每个位置只能得到一组权重。**多头注意力（Multi-Head Attention，MHA）**把 d 维切成 H 份，每份 $d_h = d/H$ 维独立做一次注意力，再拼回来。不同的头可以关注不同的东西（比如一个头看前一个字符，另一个头看同一个单词的开头）。

参数量不变（还是三个 `[d, d]` 矩阵），只是 reshape：

```python
q, k, v = self.qkv(x).split(d, dim=-1)                    # 各 [B, T, d]
q, k, v = (t.view(B, T, H, hd).transpose(1, 2)             # 拆头 -> [B, H, T, hd]
           for t in (q, k, v))
o = attention_by_hand(q, k, v)                              # [B, H, T, hd]
o = o.transpose(1, 2).contiguous().view(B, T, d)            # 合头 -> [B, T, d]
return self.proj(o)                                         # 输出投影 W_O: [d, d]
```

H 维放在 T 之前，是为了让矩阵乘法把 B 和 H 都当作批维度：`[B, H, T, hd] @ [B, H, hd, T] -> [B, H, T, T]`。合头之后的输出投影 $W_O$（`[d, d]`）把各头的结果混合。所以每层注意力共 $4d^2$ 个参数（不带偏置）。

**生产中的差别：** 2026 年的模型几乎不用"K、V 头数 = Q 头数"的原始 MHA。Qwen3-8B 和 Llama-3.1-8B 的 config 都是 32 个 Q 头、8 个 KV 头（`num_key_value_heads: 8`），即分组查询注意力（Grouped-Query Attention，GQA），4 个 Q 头共享一组 K/V，K/V 投影各只有 $d \times 8 d_h$。DeepSeek 系列用 MLA（低秩压缩 KV）、V4 又在其上做压缩与稀疏（CSA/HCA）。动机都是推理时 KV 缓存太大，见[第 11 篇](11-kv-compression.md)和[第 12 篇](12-sparse-attention.md)。本篇的 MHA 是这些变体的共同基础：它们只改"K、V 从哪来、存多少"，第 ②–⑥ 步不变。

## 5. MLP：每个位置独立做非线性变换

注意力在位置之间搬运信息，但它对 V 只做加权平均（线性）。每个 block 还有一个**前馈网络（Feed-Forward Network，FFN，也常叫 MLP）**，对每个位置独立做一次非线性变换。模型的大部分参数在这里。

GPT-2 时代的 FFN 是"升维 → GELU → 降维"。2026 年主流（Qwen3、Llama-3、DeepSeek-V4 的每个专家）用 **SwiGLU**（[Shazeer 2020, GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)）：

$$\text{FFN}(x) = W_{\text{down}}\big(\text{SiLU}(xW_{\text{gate}}) \odot xW_{\text{up}}\big)$$

- $x$：`[T, d]`；$W_{\text{gate}}, W_{\text{up}}$：`[d, h]`；$W_{\text{down}}$：`[h, d]`。h 是中间维度（`intermediate_size`）。
- $\text{SiLU}(z) = z\cdot\sigma(z)$，$\sigma$ 是 sigmoid。$\odot$ 是逐元素乘。
- 一支算"门"，另一支算"值"，门控制每个中间通道放多少过去。论文在相同参数量下比较，GLU 类变体的困惑度（perplexity，$e^{\text{loss}}$，越低越好，定义见[第 03 篇](03-training.md)）比 ReLU/GELU 低。

三个矩阵共 $3dh$ 个参数。为了和"$h=4d$ 的两矩阵 FFN"（$8d^2$）参数量相当，常取 $h\approx\frac{8}{3}d$。我们的代码取 $d=192$，$h=512$。真实模型不严格遵守：Qwen3-8B 是 $d=4096$、$h=12288$（3 倍），Llama-3.1-8B 是 $h=14336$（3.5 倍）。

```python
def forward(self, x):                                       # x: [B, T, d]
    return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))   # 中间 [B, T, h]
```

在混合专家（Mixture of Experts，MoE）模型里，这个 FFN 被复制成很多份"专家"，每个 token 只走其中几个。DeepSeek-V4-Flash 每层 1 个共享专家 + 256 个路由专家，每个专家中间维度 2048，每 token 激活 6 个（技术报告 4.2.1 节）。专家内部仍然是 SwiGLU。见[第 09 篇](09-mixture-of-experts.md)。

## 6. 残差连接与归一化

### 6.1 残差

每个子层不直接替换输入，而是把输出**加回**输入：

```python
x = x + self.attn(self.norm1(x))
x = x + self.mlp(self.norm2(x))
```

为什么：反向传播时，$x + f(x)$ 对 $x$ 的梯度是 $I + \partial f/\partial x$。那个 $I$ 让梯度可以不经任何子层直接从最后一层流回第一层。没有残差，梯度要连续乘几十个雅可比矩阵（Jacobian，每个子层输出对输入的偏导数矩阵，shape `[d, d]`），很容易衰减到 0 或爆炸，深层网络就训不动（[He et al. 2015](https://arxiv.org/abs/1512.03385)）。练习 2 会看到，即使只有 4 层，去掉残差后 loss 也慢得多。

DeepSeek-V4 把普通残差换成了 mHC（Manifold-Constrained Hyper-Connections）。按报告 2.2 节：残差流宽度从 d 扩成 $n_{hc}\times d$（V4 取扩展因子 4），层间用一个被约束为双随机矩阵（每行每列非负且和为 1）的小矩阵混合这几路残差，约束保证映射的谱范数不超过 1，用于避免深层堆叠时数值不稳定；每层实际输入仍是 d 维。普通残差是它 $n_{hc}=1$ 的特例。本篇代码只实现普通残差。

### 6.2 归一化：RMSNorm 与 pre-norm

残差流一层层累加，数值幅度会漂移。归一化把每个位置的向量缩放到稳定的尺度后再送进子层。

**LayerNorm**（GPT-2 使用）：减均值、除标准差、再乘可学习的 $\gamma$ 加 $\beta$。
**RMSNorm**（[Zhang & Sennrich 2019](https://arxiv.org/abs/1910.07467)，Qwen3、Llama-3、DeepSeek-V4 使用）：不减均值，只除以均方根：

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{m=1}^d x_m^2 + \epsilon}} \odot \gamma$$

$x$ 是一个位置的 d 维向量，$\gamma$ 是 d 维可学习缩放，$\epsilon$ 防止除零（Qwen3 取 1e-6）。论文的论点是 LayerNorm 的"减均值"对效果不必要，去掉后少一次归约，更快。每个 RMSNorm 只有 d 个参数。

```python
def forward(self, x):                            # x: [B, T, d]
    rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()   # [B, T, 1]
    return x * rms * self.weight
```

**pre-norm**：归一化放在子层之前（`x + f(norm(x))`），而不是原始 Transformer 的 post-norm（`norm(x + f(x))`）。pre-norm 下残差通路上没有任何归一化，就是一条纯加法链，梯度直通，深层训练更稳；代价是残差流幅度随层数增长，所以最后输出头前要再加一个最终归一化（代码里的 `norm_f`）。

## 7. 输出头与 logits

最后一层之后做一次 RMSNorm，再乘输出矩阵 $W_{\text{head}}$（`[d, V]`）：

$$\text{logits} = \text{RMSNorm}(x_L)\,W_{\text{head}}$$

$x_L$ 是最后一层输出，shape `[B, T, d]`；logits 的 shape 是 `[B, T, V]`。

logits 是未归一化的分数，softmax 后是下一个 token 的概率。训练时用交叉熵损失（cross-entropy）比较 logits 和真实下一个 token（[第 03 篇](03-training.md)详讲）。生成时取最后一个位置的 logits，除以温度（temperature）后采样：

```python
logits, _ = self(idx[:, -T_max:])
probs = (logits[:, -1, :] / temperature).softmax(-1)      # [B, V]
idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
```

这个循环每生成一个 token 都重算整个前缀，非常浪费。[第 04 篇](04-inference-kv-cache.md)用 KV 缓存解决。

有的模型让 $W_{\text{head}}$ 与词嵌入 $E$ 共用（`tie_word_embeddings: true`）。Qwen3-8B 和 Llama-3.1-8B 的 config 都是 `false`，本篇代码也不共享。

## 8. 参数量：公式、代码、真实模型

把上面每一块加起来（不带偏置，记 L 为层数）：

$$N = \underbrace{Vd}_{\text{词嵌入}} + \underbrace{T_{\max}d}_{\text{位置}} + L\big(\underbrace{4d^2}_{\text{注意力}} + \underbrace{3dh}_{\text{SwiGLU}} + \underbrace{2d}_{\text{两个 RMSNorm}}\big) + \underbrace{d}_{\text{最终 norm}} + \underbrace{dV}_{\text{输出头}}$$

本篇配置 $V=65$、$T_{\max}=128$、$d=192$、$L=4$、$h=512$，脚本输出：

```
d=192 heads=6 layers=4 hidden=512  参数量 公式=1,820,736  代码=1,820,736
```

注意头数 H 不出现在公式里：拆头只是 reshape。

换成 GQA 后注意力项变成 $2d^2 + 2d\cdot n_{kv} d_h$（Q 和 O 是 `[d,d]`，K、V 是 `[d, n_kv·d_h]`），去掉位置项。用 config 里的数代入：

| 模型 | V | d | L | h | $n_{kv}\times d_h$ | 公式结果 |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | 128,256 | 4096 | 32 | 14,336 | 8×128 | 8,030,261,248 |
| Qwen3-8B | 151,936 | 4096 | 36 | 12,288 | 8×128 | 8,190,726,144 + 9,216 = 8,190,735,360 |

Qwen3 每层还在每个头的 q、k 上各做一次 RMSNorm（`q_norm`、`k_norm`，各 $d_h=128$ 个参数，所有头共享），36 层共 $36\times2\times128=9{,}216$ 个参数，加上后正好等于 Hugging Face 上 safetensors 的实际参数总数 8,190,735,360；Llama-3.1-8B 的公式结果也与其 safetensors 总数 8,030,261,248 完全一致。和官方标称的 8.0B、8.2B 吻合。数字分布也值得看：Llama-3.1-8B 每层 MLP 1.76 亿参数、注意力 4200 万，MLP 占 block 参数的 80%；嵌入和输出头合计 10.5 亿，占全模型 13%。

## 9. 训练循环（概览）

训练细节在[第 03 篇](03-training.md)；损失、梯度和梯度下降的基本概念见[机器学习基础](01a-ml-basics.md)。这里只需要知道循环长这样：

```python
for step in range(steps):
    x, y = get_batch("train")          # x, y: [B, T]，y 是 x 右移一位
    _, loss = model(x, y)              # 前向 + 交叉熵
    opt.zero_grad(set_to_none=True)
    loss.backward()                    # 反向传播算梯度
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()                         # AdamW 更新参数
```

学习率先 100 步线性预热（warmup），再余弦衰减到 0。

### 真实运行结果

命令：`python 02_gpt.py`（默认 2000 步，B=32，T=128，Apple Silicon，MPS）。完整输出：

```
device=mps  chars=1,115,394  vocab=65  train_tokens=1,003,854
手写注意力 vs F.scaled_dot_product_attention: max|diff| = 2.38e-07
d=192 heads=6 layers=4 hidden=512  参数量 公式=1,820,736  代码=1,820,736
step     0  train 4.239  val 4.239  lr 1.0e-05     2.7s
step   200  train 2.257  val 2.290  lr 9.8e-04    39.0s
step   400  train 1.747  val 1.921  lr 9.0e-04    73.2s
step   600  train 1.567  val 1.742  lr 7.9e-04   108.2s
step   800  train 1.453  val 1.642  lr 6.5e-04   134.9s
step  1000  train 1.377  val 1.581  lr 5.0e-04   161.7s
step  1200  train 1.319  val 1.569  lr 3.5e-04   183.4s
step  1400  train 1.284  val 1.521  lr 2.1e-04   210.9s
step  1600  train 1.240  val 1.486  lr 9.5e-05   244.8s
step  1800  train 1.207  val 1.504  lr 2.4e-05   266.8s
step  2000  train 1.222  val 1.506  lr 0.0e+00   288.8s
训练用时 288.8s，初始理论 loss=ln(V)=4.174
```

训练约 5 分钟（289 s）；复核时机器上同时跑着别的任务，用时 322 s，loss 和采样结果逐位相同（固定随机种子）。

怎么读这些数：

- 第 0 步 loss 4.239，接近 $\ln 65 = 4.174$，也就是"在 65 个字符上均匀猜"的损失。说明初始化正常。
- 最终验证集 loss 约 1.5（最低 1.486）。nanoGPT README 中 A100 上 6 层、d=384、T=256 的配置最好验证 loss 是 1.4697；我们的模型小一个量级、训练 5 分钟，差距合理。
- 1000 步后训练 loss 继续降、验证 loss 基本停在 1.5，已开始过拟合（训练集上记得越来越细，泛化不再提升）。

以 `ROMEO:\n` 开头、温度 0.8 采样 400 个字符（真实输出）：

```
ROMEO:
Trust me the duke and dust thou with the death,
She should shall, my unhappy saint nepherd.

FRIAR LAURENCE:
Is content your heart. I will her gone, go with him
To about that enternation lives a thousand's
the count of heaven clouds, when he had heard it all.

ISABELLA:
Shall the country Angelo?

KING RICHARD III:
Will you in a smock, much field of justice
And so the fast of love in me with Mantua
```

模型学会了剧本格式（大写人名 + 冒号 + 换行）、真实角色名、大部分英文单词拼写和断行节奏；语义不连贯，还会造出 "nepherd" "enternation" 这种不存在的词。这就是 180 万参数、字符级、5 分钟训练的水平。

<div class="callout prod"><strong>生产中怎么做：</strong>
<ul>
<li><strong>block 结构</strong>：2026 年开源模型的主干仍是本篇的 pre-norm + RMSNorm + SwiGLU。改动集中在三处：注意力（GQA、MLA、DeepSeek-V4 的 CSA/HCA 压缩稀疏注意力、Qwen/Kimi 的线性注意力混合层，见第 11–13 篇）、FFN（换成 MoE，见第 09 篇）、残差（DeepSeek-V4 的 mHC）。</li>
<li><strong>规模</strong>：DeepSeek-V4-Flash 43 层、hidden 4096、284B 总参数 / 13B 激活；V4-Pro 61 层、hidden 7168、1.6T / 49B 激活（技术报告 4.2.1 节与摘要）。</li>
<li><strong>位置</strong>：不用可学习绝对位置，用 RoPE（DeepSeek-V4 在 CSA/HCA 中只对部分维度用 RoPE，技术报告）。</li>
<li><strong>数值</strong>：权重 BF16 存储、训练用混合精度（第 03 篇）；注意力用 FlashAttention 类融合内核，不物化 <code>[T, T]</code> 分数矩阵（第 06 篇）；q/k 加 RMSNorm 防止注意力分数爆炸。</li>
<li><strong>训练</strong>：数据按文档打包成定长序列；DeepSeek-V4 预训练用样本级注意力掩码（sample-level attention masking），即一个序列里不同文档之间互相看不见，比本篇的纯因果掩码多一层限制。</li>
</ul></div>

## 读论文时怎么定位

一篇改 Transformer 结构的论文，先问它改的是哪一个零件：

- **注意力的打分/掩码/KV 来源**（GQA、MLA、稀疏、线性注意力）：主要 tradeoff 是质量 vs KV 缓存大小与长序列计算量。看它在长上下文评测（如 RULER，在长文本里检索/追踪信息的合成评测）和解码吞吐上的数字，以及是否已在 DeepSeek/Qwen/Kimi 的发布模型中使用。
- **FFN**（激活函数、MoE、专家粒度）：tradeoff 是每 token 计算量 vs 总参数量与通信。DeepSeek-V4 报告第 3 节甚至提议把 SwiGLU 换成不含指数和除法的逐元素激活，理由是减少矩阵乘（General Matrix Multiply，GEMM）之后的逐元素处理开销——这是硬件效率驱动的改动，不是质量驱动。
- **残差/归一化**（mHC、QK-Norm、归一化位置）：tradeoff 是训练稳定性 vs 额外计算和实现复杂度。这类改动往往只在大规模、深层时才显出差别，小模型实验的结论要打折扣。
- **离生产多远**：在 ≥ 数十亿参数、≥ 万亿 token 上验证过、并被至少一个主流开源模型采用的，可以认为接近生产；只在 GPT-2 small 规模上报告困惑度的，先当作假设。

## 动手练习

每个练习用 `--steps 400` 跑（本机约 1 分钟），和同步数的基线比较。下面是本机真实结果（第 400 步）：

| 命令 | train | val |
|---|---|---|
| `python 02_gpt.py --steps 400`（基线，6 头） | 2.008 | 2.077 |
| `--heads 1` | 1.764 | 1.906 |
| `--no-residual` | 3.313 | 3.342 |
| `--no-scale` | 1.716 | 1.862 |

注意 `--steps 400` 时学习率在 400 步内衰减完，所以基线数字和 2000 步完整运行的第 400 步不同。只有一次种子，差距 0.1 级别的结论不可靠。

1. **改头数。** `--heads 1`、`--heads 12`。预期：参数量打印完全不变（验证 H 不进公式）。我们的短训练里 1 头反而更好；这个规模下每头 $d_h$ 变小（6 头时 32 维）的影响和多头的好处互相抵消。用默认 2000 步再比较一次，并换 2 个 `--seed`，看结论是否稳定。
2. **去掉残差。** `--no-residual`。预期：明显更差——400 步时 val 3.34 vs 2.08，和"只按字符出现频率猜"的损失（tiny Shakespeare 的单字符熵，实测 3.313）几乎相同，也就是 4 层网络基本没学到上下文。再把 `--layers` 调到 8，差距应更大。
3. **去掉 √d 缩放。** `--no-scale`。真实结果：短训练里没有变差（val 1.86）。原因：$d_h=32$、权重初始化标准差 0.02，初始分数远小于 1，softmax 本来就不饱和。改 `--d_model 512 --heads 2`（$d_h=256$）再比较，并观察权重是否更接近 one-hot：`attention_by_hand` 只接收 q、k、v，权重 `w` 是函数内的局部变量，所以在 `w = scores.softmax(dim=-1)` 下一行临时加 `print(w.max(-1).values.mean().item())`（只在评估时打印，或加一个计数器只打印前几次）。
4. **SwiGLU 换回 GELU MLP。** 写一个 `nn.Linear(d, 4d) → GELU → nn.Linear(4d, d)` 的 MLP，参数量公式里 $3dh$ 换成 $8d^2$。注意本配置下 $8d^2 = 3dh = 294{,}912$，参数量仍是 1,820,736，正好是公平比较。预期 loss 略差或持平。

KV 缓存留到[第 04 篇](04-inference-kv-cache.md)的练习。

## 延伸阅读

- Karpathy，[Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)（视频）与 [nanoGPT](https://github.com/karpathy/nanoGPT)：本篇的讲解顺序和数据集来源。README 写明 nanoGPT 已不再维护，后续项目是 [nanochat](https://github.com/karpathy/nanochat)。
- Vaswani et al.，[Attention Is All You Need](https://arxiv.org/abs/1706.03762)（2017）：缩放点积注意力与多头注意力原文。
- Shazeer，[GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)（2020）：SwiGLU。
- Zhang & Sennrich，[Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)（2019）：RMSNorm。
- He et al.，[Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)（2015）：残差连接。
- DeepSeek-AI，[DeepSeek-V4 技术报告](https://arxiv.org/abs/2606.19348)（2026）：2.2 节 mHC、第 2 章 q/KV RMSNorm 与部分 RoPE、4.2.1 节模型配置。
- PyTorch，[scaled_dot_product_attention 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)。
- Karpathy，[minbpe](https://github.com/karpathy/minbpe)：最小 BPE 分词器实现。
