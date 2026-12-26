---
title: 位置编码与长上下文：RoPE 与 YaRN
desc: 注意力为什么看不到顺序；RoPE 怎么用旋转把相对位置写进点积；YaRN 与 Llama-3.1 缩放怎么把 8K 模型拉到 128K/1M；长上下文怎么训、怎么测。
date: 2026/12/26
---

**这一篇解决什么问题：** 注意力本身不知道 token 的先后顺序，模型必须另外得到位置信息。2026 年几乎所有生产模型的全注意力层都用旋转位置编码（Rotary Position Embedding，RoPE），并用 YaRN 一类的频率缩放把上下文从预训练长度扩到 128K–1M。读完你能：

- 写出 RoPE 的代码，并用数字验证「点积只依赖相对位置」；
- 看懂 `config.json` 里的 `rope_theta`、`rope_scaling`（`yarn` / `llama3`）每个字段在改什么；
- 解释为什么模型超过训练长度会坏，YaRN 修的是哪一部分，没修的是哪一部分；
- 读长上下文评测（大海捞针 NIAH：在长文里藏一句话让模型找出来；RULER：一组合成的检索/多跳/聚合任务；MRCR：在大量相似对话请求里找出指定的那一个；详见第 8 节）时知道它们测了什么、没测什么。

**预计用时（按一个月、约 120 小时的总预算）：** 阅读 2 小时 + 动手 2.5 小时（四个练习都做完，并对照两个真实 config）。前置：[02 篇的注意力](02-gpt-from-scratch.md)，以及 [01a 篇](01a-ml-basics.md)里「训练 = 根据损失调参数」的概念。

讲解顺序参考了 EleutherAI 的 [Rotary Embeddings: A Relative Revolution](https://blog.eleuther.ai/rotary-embeddings/)：先说清楚为什么需要位置，再从二维旋转推到高维，最后看实现。扩展部分直接以今天生产里的 YaRN 和 Llama-3.1 规则为主线，历史方法只交代到能解释它们为止。

## 1. 注意力看不到顺序

回顾注意力：输入 $X$（shape `[seq, d_model]`，$d_\text{model}$ 是模型宽度；本篇后面的 $d$ 专指 head_dim）经过三个矩阵得到 $Q=XW_Q$、$K=XW_K$、$V=XW_V$，输出是

$$\text{Attn}(X)=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right)V$$

$QK^\top$ 的第 $(i,j)$ 个元素只是第 $i$ 个 token 的 query 和第 $j$ 个 token 的 key 的点积，里面没有 $i$、$j$ 本身。所以如果把输入的行顺序打乱（置换 $P$），输出也只是被同样打乱：$\text{Attn}(PX)=P\,\text{Attn}(X)$。「狗咬人」和「人咬狗」对每个词得到的表示完全一样。

代码验证（[10_rope.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/10_rope.py) 第一段）：

```
[置换] 打乱输入顺序后，输出只是同样被打乱：max|out[perm]-out_perm| = 3.55e-15
```

误差是 float64 的舍入级别，即完全相等。因果掩码（causal mask）会让模型间接推出一点位置信息，但不够可靠，所以要显式加入位置。

## 2. 两种加法：绝对位置 vs 相对位置

最早的 Transformer 把一个「位置向量」$p_i$（固定的正弦函数或可学习的表 `[max_len, d_model]`）**加**到第 $i$ 个 token 的输入上。问题有两个：

- 可学习表只有 `max_len` 行，超过就没有向量可查；
- 模型真正需要的往往是「这个 key 离我多远」，而加法把位置和内容混在一起，点积 $(x_i+p_i)^\top W_Q^\top W_K (x_j+p_j)$ 展开后有四项，相对距离 $i-j$ 只能被间接学出来。

RoPE 的目标：**让 $q_m\cdot k_n$ 只通过 $m-n$ 依赖位置**，并且不加任何新的可训练参数。

## 3. RoPE：二维情形

先看只有 2 维的 query $q=(q_0,q_1)$。把它当成平面上的向量，在位置 $m$ 时逆时针旋转角度 $m\theta$：

$$R(m\theta)=\begin{pmatrix}\cos m\theta & -\sin m\theta\\ \sin m\theta & \cos m\theta\end{pmatrix},\quad \tilde q_m=R(m\theta)\,q,\quad \tilde k_n=R(n\theta)\,k$$

旋转矩阵满足 $R(a)^\top R(b)=R(b-a)$（转 $a$ 再反着转 $a$ 等于没转），所以

$$\tilde q_m^\top \tilde k_n = q^\top R(m\theta)^\top R(n\theta)\,k = q^\top R\big((n-m)\theta\big)\,k$$

结果只含 $n-m$。另外旋转不改变长度，$|\tilde q_m|=|q|$，不会放大或缩小注意力分数的量级。

<figure>
<svg viewBox="0 0 420 200" style="width:100%;max-width:520px">
<circle cx="110" cy="100" r="70" fill="none" stroke="#ccc"/><circle cx="310" cy="100" r="70" fill="none" stroke="#ccc"/>
<line x1="110" y1="100" x2="170" y2="64" stroke="#d33" stroke-width="3"/><line x1="110" y1="100" x2="146" y2="40" stroke="#36c" stroke-width="3"/>
<path d="M150 76 A40 40 0 0 0 132 66" fill="none" stroke="#333"/><text x="150" y="60" font-size="12">Δθ</text>
<line x1="310" y1="100" x2="330" y2="33" stroke="#d33" stroke-width="3"/><line x1="310" y1="100" x2="280" y2="37" stroke="#36c" stroke-width="3"/>
<path d="M318 72 A30 30 0 0 0 298 74" fill="none" stroke="#333"/><text x="300" y="60" font-size="12">Δθ</text>
<text x="40" y="190" font-size="13">位置 m=10, n=3：红 q，蓝 k</text><text x="230" y="190" font-size="13">m=1010, n=1003：一起多转了，夹角不变</text>
</svg>
<figcaption>二维 RoPE：q、k 各按自己的位置旋转；两者夹角只取决于 m−n，点积因此只依赖相对位置。</figcaption>
</figure>

## 4. RoPE：推广到 head_dim 维

把 head_dim（例如 128）个维度两两配对成 64 对，第 $i$ 对用自己的角速度 $\theta_i$：

$$\theta_i = b^{-2i/d},\qquad i=0,1,\dots,\tfrac{d}{2}-1$$

- $d$：head_dim（每个注意力头的向量长度），常见 128；
- $b$：基数（config 里的 `rope_theta`），原始论文 10000，Llama 3 为 500000；
- 第 0 对 $\theta_0=1$，每个 token 转 1 弧度，约 6.28 个 token 转一圈（高频）；最后一对 $\theta_{63}=b^{-126/128}\approx b^{-1}$，转得极慢（低频）。

每一对都是第 3 节的二维旋转，点积是 64 个二维点积之和，所以整体仍只依赖 $m-n$。RoPE 只作用在 $q$、$k$ 上，**不作用在 $v$ 上**，在 $QK^\top$ 之前施加。

核心代码（相邻两维配对；Hugging Face 的 Llama 实现把前半和后半配对，数学上等价，只是权重排列不同）：

```python
def rope_freqs(head_dim, base=10000.0):
    # theta_i = base^(-2i/d)；shape [head_dim/2]
    return base ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)

def apply_rope(x, pos, inv_freq):
    # x: [..., seq, head_dim]；pos: [seq]；inv_freq: [head_dim/2]
    ang = pos[:, None].to(inv_freq.dtype) * inv_freq[None, :]   # [seq, head_dim/2]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]                         # 每对的两个分量
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out
```

真实输出（同一对随机 $q,k$，head_dim=128，平移位置）：

```
   m=    10, n=     3, m-n=7: q·k = +1.2765079152
   m=  1010, n=  1003, m-n=7: q·k = +1.2765079152
   m= 50007, n= 50000, m-n=7: q·k = +1.2765079152
[RoPE] |q|=12.365373  |RoPE(q,12345)|=12.365373
[RoPE] 与复数乘法实现的差 max = 4.44e-16
[RoPE/mps] [2,8,512,128] 平移 100 后注意力分数最大相对误差 = 7.40e-06（float32）
```

平移 1000 或 50000 个位置，点积前 10 位小数不变；范数不变；在 Apple GPU（mps）上的批量版本 float32 相对误差 7.4e-6，是单精度舍入。

下面的交互图里，拖动位置 $m$，看 6 个频率对各自转多少；勾选「同时画 k」后会看到红蓝两根一起转、夹角固定。

<div class="viz" id="rope-rotation-viz"></div>
<script src="/llm-fundamentals/assets/10-rope-rotation.js"></script>

### 频率谱：base 决定「最长能分辨多远」

每一对转一整圈需要 $\lambda_i = 2\pi/\theta_i$ 个 token（波长）。真实输出：

```
   base=   10000: 最短 6.28，第 32 对 628，最长 54,410；波长 > 8192 的对数 = 14 / 64
   base=  500000: 最短 6.28，第 32 对 4443，最长 2,559,196；波长 > 8192 的对数 = 29 / 64
```

![RoPE 波长谱，base 10000 与 500000](/llm-fundamentals/assets/10-rope-frequencies.png)

高频对的角度对小的距离差很敏感，用来分辨「相邻几个 token」；低频对在几千 token 内几乎不动，携带「大约多远」的粗信息。Llama 3 论文写明把 base 提到 500,000 是为了更好地支持长上下文（论文 3.2 节，引用 Xiong et al. 2023 的 32K 实验）。base 越大，低频对越多、越慢。

### 部分 RoPE（partial RoPE）

不是每一维都要旋转。DeepSeek-V4 的 CSA/HCA 只对 query 和 KV 条目的**最后 64 维**做 RoPE，其余维度不带位置；因为它的 KV 条目同时充当 key 和 value，加权求和后的输出会带上绝对位置，所以报告还对注意力输出的最后 64 维用位置 $-i$ 再转一次，抵消成相对位置（[DeepSeek-V4 报告](https://arxiv.org/abs/2606.19348) 2.3.3 节）。MLA 的「解耦 RoPE」也是部分 RoPE 的一种，见 [11 篇](11-kv-compression.md)。

还有走得更远的：Kimi Linear 的全注意力（MLA）层完全不用位置编码（NoPE），把位置和「越近越重要」的偏好交给线性注意力层（KDA）负责（[Kimi Linear](https://arxiv.org/abs/2510.26692) 第 4 节）。Qwen3.8-Flash-Next 报告则说保留 RoPE：预训练时 RoPE 与 NoPE 差别不大，但 NoPE 版本后训练后无休止生成（不停止输出）的比例明显更高（[arXiv 2608.30320](https://arxiv.org/abs/2608.30320) 第 2 节）。这类混合架构见 [13 篇](13-linear-attention-hybrid.md)。

## 5. 为什么超过训练长度会坏

假设模型在长度 $L$ 内训练。对第 $i$ 对，训练时见过的角度范围是 $[0,(L-1)\theta_i]$：

- 高频对（$\lambda_i \ll L$）转了很多圈，所有角度都见过，长度变长没问题；
- 低频对（$\lambda_i > L$）在训练里连一圈都没转完，位置超过 $L$ 时出现**从未见过的角度**。

```
[外推] base=1e4 最低频一对在 L=4096 内最大角度 0.473 rad （27.1°）；位置 32768 时 3.784 rad —— 训练时没见过
```

模型的权重只在见过的角度上被训练过，遇到新角度时注意力分数可能变得很大且没有意义。Position Interpolation 论文（Chen et al. 2023）把这一点作为出发点：外推会产生「灾难性的高注意力分数」，而把位置压缩回训练范围（位置除以 $s$）在理论上界上要小约 600 倍。

另外两个问题 RoPE 修不了：一是**模型从没学过怎么用 100K 之外的信息**，这需要长数据训练；二是序列越长、softmax 的分母越大，注意力分布越平，下面 YaRN 的温度项就是处理这个。

## 6. 今天的做法：按频率分段缩放

设扩展倍数 $s=L'/L$（新长度 / 原长度）。三个思路只差在「每一对频率乘多少」：

- **位置插值（Position Interpolation，PI）：** 所有 $\theta_i$ 除以 $s$。不再外推，但高频对也被压缩了，相邻 token 更难区分。
- **NTK-aware 缩放：**（名字来自神经正切核 Neural Tangent Kernel 理论，这里不需要懂它）改基数 $b'=b\cdot s^{d/(d-2)}$，高频几乎不动、低频接近除以 $s$。不训练时效果好，但 YaRN 论文指出部分维度仍轻微外推，微调后不如 PI。
- **YaRN（生产主流）：** 用每对在原训练长度里转的圈数 $r_i=L/\lambda_i$ 分三段（论文里称 NTK-by-parts）：

$$\theta_i' = \Big(1-\gamma(r_i)\Big)\frac{\theta_i}{s} + \gamma(r_i)\,\theta_i,\qquad \gamma(r)=\begin{cases}0 & r<\alpha\\ 1 & r>\beta\\ \frac{r-\alpha}{\beta-\alpha} & \text{其他}\end{cases}$$

- $r_i<\alpha$（训练里没转满 $\alpha$ 圈的低频对）：完全插值，等同 PI；
- $r_i>\beta$（转了很多圈的高频对）：完全不动；
- 中间线性过渡。Llama 系推荐 $\alpha=1,\beta=32$，对应 DeepSeek-V3 config 里的 `beta_slow: 1`、`beta_fast: 32`。

YaRN 还加一个**注意力温度**：把 logits（softmax 之前的分数 $q\cdot k/\sqrt{d}$）除以 $t$，推荐 $\sqrt{1/t}=0.1\ln s+1$（论文式 15，在 LLaMA 7B–65B 上拟合）。实现上把 $q$、$k$ 都乘 $\sqrt{1/t}$，不改注意力内核。

真实输出（head_dim=128，$s=8$，新频率 / 原频率，第 0/16/32/48/63 对）：

```
   PI             0.125 0.125 0.125 0.125 0.125
   NTK-aware      1.000 0.590 0.348 0.205 0.125
   YaRN (L=4096)  1.000 1.000 0.281 0.125 0.125
   Llama-3.1 (base=5e5,factor=8): 不变 29 对，除以 8 的 29 对，平滑过渡 6 对
   YaRN 注意力温度 sqrt(1/t)=0.1 ln s+1: s= 8 -> 1.2079
   YaRN 注意力温度 sqrt(1/t)=0.1 ln s+1: s=40 -> 1.3689
```

![四种缩放的逐对比例曲线](/llm-fundamentals/assets/10-rope-scaling.png)

### 对照真实 config

DeepSeek-V3 的 [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json)（已核对）：

```json
"rope_theta": 10000,
"rope_scaling": {"type": "yarn", "factor": 40, "original_max_position_embeddings": 4096,
                 "beta_fast": 32, "beta_slow": 1, "mscale": 1.0, "mscale_all_dim": 1.0},
"max_position_embeddings": 163840
```

即在 4K 上训练、用 YaRN 扩 40 倍到 160K（4096×40=163840），温度项 $0.1\ln 40+1\approx1.369$。

2026 年的 DeepSeek-V4-Pro [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json)（已核对）用同一套 YaRN 字段，只是起点更长：

```json
"rope_theta": 10000,
"rope_scaling": {"type": "yarn", "factor": 16, "original_max_position_embeddings": 65536,
                 "beta_fast": 32, "beta_slow": 1},
"max_position_embeddings": 1048576,
"compress_rope_theta": 160000
```

即 64K×16=1M。`compress_rope_theta` 是 CSA/HCA 压缩条目用的另一个更大的 base；官方参考推理代码里，带压缩的层用这个 base 并开 YaRN，纯滑窗层则用 `rope_theta` 且关掉 YaRN（`inference/model.py` 注释：「disable YaRN and use base rope_theta in pure sliding-window attention」），因为滑窗只看最近 128 个 token，用不到长距离位置。

Llama-3.1-8B 的 [config.json](https://huggingface.co/unsloth/Llama-3.1-8B/blob/main/config.json)（Meta 官方仓库需登录，此处为公开镜像，字段一致）：

```json
"rope_theta": 500000.0,
"rope_scaling": {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                 "high_freq_factor": 4.0, "original_max_position_embeddings": 8192},
"max_position_embeddings": 131072
```

`llama3` 规则和 YaRN 的分段思想相同，只是按波长分界：波长 < 8192/4=2048 的对不动，> 8192/1=8192 的对除以 8，中间平滑；没有温度项。代码中 `llama31_freqs` 按 Hugging Face transformers 的 `_compute_llama3_parameters` 逻辑实现，输出「29 对不变、29 对除以 8、6 对过渡」。

## 7. 长上下文是训出来的，不是改 config 改出来的

缩放只让位置「不越界」，模型仍要在长数据上训练才能用好远处的信息。主流做法是**逐步加长**，因为注意力计算量随长度平方增长，一开始就用长序列太贵：

- Llama 3 405B：长上下文阶段放在预训练最后，从 8K 分**六个阶段**加到 128K，共约 800B token；每个阶段的通过标准是短上下文评测完全恢复、且大海捞针在该长度下全对（[Llama 3 论文](https://arxiv.org/abs/2407.21783) 3.4.2 节）。
- DeepSeek-V4：训练从 4K 开始，逐步扩到 16K、64K、1M；前 1T token 用稠密注意力热身，到 64K 时引入稀疏注意力（报告 4.2 节）。
- YaRN 论文本身：$s=16$ 的 Llama 2 只在 PG19 切成 64K 片段上微调 400 步，不到原预训练数据的 0.1%（论文自述）。

数据上要点是：长文档本身要真的「需要」远处信息（书、代码仓库、长对话拼接），否则模型学不到用远处信息；同时混入短数据，防止短任务退化。

<div class="callout prod"><strong>生产中怎么做：</strong>
<ul>
<li>新模型：大 base（Llama 3 用 500000）+ 预训练末段逐级加长；发布时 config 里再带一个 YaRN 或 llama3 风格的 <code>rope_scaling</code>，把训练长度再放大若干倍。DeepSeek-V3 是 4K→160K 的 YaRN（factor 40），DeepSeek-V4-Pro 是 64K→1M（factor 16）。</li>
<li>推理框架：vLLM、SGLang 读取 <code>rope_scaling</code> 自动选择 cos/sin 表；用户也可以命令行覆盖（vLLM 的 <code>--hf-overrides</code> 等），但超出模型真正训练过的长度，质量没有保证。</li>
<li>cos/sin 表在服务启动时按最大长度预计算好，RoPE 通常和 QKV 投影或注意力内核融合，开销很小。</li>
<li>混合架构正在改变位置编码的角色：Kimi Linear 的 MLA 层用 NoPE，Qwen3.8-Flash-Next 保留 RoPE；DeepSeek-V4 只在 64 维上做部分 RoPE。</li>
</ul></div>

## 8. 怎么测长上下文

- **大海捞针（Needle-in-a-Haystack，NIAH）：** 在一大段无关文本里藏一句话（例如一个随机数），问模型这句话是什么，按「长度 × 插入深度」画热力图。只测**单点检索**，几乎所有现代模型都能接近满分，区分度低。
- **RULER**（[Hsieh et al. 2024](https://arxiv.org/abs/2404.06654)）：13 个合成任务，除了多种 NIAH 变体，还有多跳追踪（变量赋值链）和聚合（统计高频词）。17 个模型都声称支持 ≥32K，但只有约一半在 32K 仍过阈值（阈值取 Llama2-7B 在 4K 的分数）；论文给出「声称长度 vs 有效长度」表，例如 Mistral-v0.2 声称 32K、有效 16K。
- **MRCR（多轮共指消解，Multi-round Co-reference Resolution）：** OpenAI 公开的[数据集](https://huggingface.co/datasets/openai/mrcr)把很多相似请求（比如「写一首关于企鹅的诗」）混在长对话里，要求模型复现「第 k 个」这类请求的回答，并在开头加一个随机串；字段有 `n_needles`（2–8）、`desired_msg_index`。它测的是在大量相似干扰项里区分具体哪一个，比 NIAH 难很多。

局限：这些都是合成任务，答案的位置和形式是规整的；它们不测长文推理、跨文档综合、代码仓库级修改。分数高说明「能找到」，不说明「能用好」。

## 9. 注意力汇聚点（attention sink）

StreamingLLM（[Xiao et al. 2023](https://arxiv.org/abs/2309.17453)）发现：模型会把大量注意力分数放在开头几个 token 上，即使它们没有语义；做滑动窗口时丢掉这几个 token，困惑度（perplexity，越低越好的语言建模指标）立刻崩溃，保留它们就恢复。DeepSeek-V4 在 CSA/HCA 里改成可学习的 sink logit，加到 softmax 分母里，让一个头的注意力总和可以小于 1（报告式 27）。细节在 [12 篇](12-sparse-attention.md)。

## 读论文时怎么定位

长上下文论文通常改下面某一处：

1. **位置函数本身**（新的频率分配、部分 RoPE、NoPE）：要看在相同训练预算下是否比 RoPE + YaRN 好，以及是否需要改注意力内核。只改 cos/sin 表的方法离生产最近。
2. **扩展规则**（PI/NTK/YaRN 变体、动态缩放）：看是否需要微调、要多少数据；免训练方法通常在 RULER/MRCR 上明显差于训练过的模型。
3. **训练配方**（长度课程、数据配比）：最影响真实效果，但论文常只报 NIAH。
4. **评测**：确认是否报了 RULER/MRCR 这种多干扰项任务，是否检查短上下文是否退化。

一个判断标准：如果方法只在 NIAH 上有满分而没有 RULER 或 MRCR，先当作未经验证。

## 动手练习

1. 运行 `10_rope.py`，把 `relative_property_demo` 中的 `q·k` 改成把 $v$ 也旋转后再算 $\text{softmax}(\cdot)V$，确认输出不再只依赖相对位置。**预期：** 平移后的输出差值明显不为 0。
2. 把 `spectrum()` 的 base 改成 1,000,000，数波长 > 131072 的对数。**预期：** base=500000 时 15 对，1,000,000 时 17 对。
3. 用 `yarn_freqs` 算 $s=40$、$L=4096$ 时有多少对完全不动、多少对完全插值，并和 DeepSeek-V3 的 `beta_fast/beta_slow` 对应起来。**预期：** $r_i>32$（波长 < 128）的 21 对不动，$r_i<1$（波长 > 4096）的 18 对完全插值，中间 25 对过渡。
4. 打开交互图，base 选 500000，Δ=5000，拖动 m：哪些频率对的夹角接近 0？**预期：** 高序号（低频）对夹角很小，几乎不提供 5000 这个尺度的信息；中间的对提供主要区分。

## 延伸阅读

- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)（RoPE 原论文）
- [EleutherAI: Rotary Embeddings: A Relative Revolution](https://blog.eleuther.ai/rotary-embeddings/)（本文讲解顺序参考）
- [Extending Context Window of LLMs via Position Interpolation](https://arxiv.org/abs/2306.15595)
- [YaRN: Efficient Context Window Extension of LLMs](https://arxiv.org/abs/2309.00071)
- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)（3.2、3.4.2 节）
- [DeepSeek-V4 技术报告](https://arxiv.org/abs/2606.19348)（2.3 节部分 RoPE，4.2 节长度课程）
- [RULER](https://arxiv.org/abs/2404.06654)、[OpenAI MRCR 数据集](https://huggingface.co/datasets/openai/mrcr)
- [StreamingLLM / Attention Sinks](https://arxiv.org/abs/2309.17453)
