---
title: 推理：prefill、decode、KV 缓存、采样与投机解码
desc: 模型训练好之后怎么一个 token 一个 token 地生成；为什么要缓存 K/V、它占多少显存、怎么测延迟，以及 MTP/投机解码为什么能提速。
date: 2026/12/26
---

## 这一篇解决什么问题

[02](02-gpt-from-scratch.md) 里的 GPT 一次前向只给出"下一个 token 的概率"。真正回答一个问题要循环几百上千次。本篇讲这个循环在生产里怎么跑：哪些计算可以不重复做（KV 缓存）、它要多少显存、为什么第一个 token 和后面的 token 慢的原因不同、怎么从概率里挑 token（采样），以及怎么用一个小模型"猜"、大模型"批改"来一次产出多个 token（投机解码、MTP）。

**读完能做什么：** 对任意模型的 `config.json` 手算 KV 缓存的每 token 字节数和最大并发；看懂推理服务的 TTFT/TPOT/吞吐报表；读投机解码论文时能用接受率公式估算加速比。

**预计用时：** 全篇约 5.5 小时（阅读 2.5 + 动手 3）；两周核心路线只读其中一部分，见 [00 篇路线图](00-overview.md)。

**前置：**[ML 基础](01a-ml-basics.md)（logits、softmax 是什么）、[从零写 GPT](02-gpt-from-scratch.md)（Q/K/V、因果掩码）。

本文讲解顺序参考了 Karpathy 的 nanoGPT `generate()` 循环和 vLLM 文档的指标定义，前沿部分以 DeepSeek-V3 技术报告、Qwen4-35B-A3B 部署分析（arXiv 2612.17856）和投机解码原论文为准。

## 1. 生成循环：模型只会预测"下一个"

语言模型的接口只有一个：输入 token 序列 `idx: [B, T]`，输出 `logits: [B, T, V]`，其中 `V` 是词表大小（Qwen4 是 248,320）。第 `t` 个位置的 logits 经过 softmax 得到"第 `t+1` 个 token 是词表里每个词"的概率。生成时只用最后一个位置：

```python
for _ in range(n_new):
    logits = model(idx)                 # [B, T, V]
    nxt = pick(logits[:, -1])           # [B, 1]  从最后一个位置的分布里选一个 token
    idx = torch.cat([idx, nxt], dim=1)  # [B, T+1]  拼回去，下一轮再喂进去
```

这就是**自回归生成（autoregressive generation）**：每一步的输出成为下一步的输入，所以 token 之间天然是串行的。上面这段代码有一个明显的浪费：第 `n` 步把整段 `T+n` 个 token 全部重算，而前面 `T+n-1` 个 token 的中间结果和上一步完全一样（因果掩码保证前面的 token 看不到后面的 token，所以新 token 不会改变它们）。

## 2. KV 缓存：只算新 token

### 2.1 哪些东西可以复用

回到一层注意力。新 token 在位置 `t` 的输出需要：

- 它自己的 query：$q_t = x_t W_Q$，shape `[heads, head_dim]`；
- **所有**位置 `0..t` 的 key 和 value：$K_{0..t}$、$V_{0..t}$，shape `[kv_heads, t+1, head_dim]`。

$$o_t = \mathrm{softmax}\!\left(\frac{q_t K_{0..t}^\top}{\sqrt{d_h}}\right) V_{0..t}$$

$q_t$ 是当前 token 的查询向量，$K_{0..t}, V_{0..t}$ 是到目前为止每个 token 的键/值向量，$d_h$ 是 head_dim。旧 token 的 $K, V$ 只依赖旧 token 自己的输入，和新 token 无关，所以算一次存起来即可。这就是 **KV 缓存（Key-Value Cache，KV Cache）**。query 不需要缓存：旧 token 的 query 只在算旧 token 的输出时用过，之后再也用不到。

<figure>
<svg viewBox="0 0 640 210" width="100%" xmlns="http://www.w3.org/2000/svg" font-size="13">
<text x="10" y="20">第 t 步（decode）一层注意力里发生的事</text>
<rect x="10" y="40" width="60" height="30" fill="#ed7d31"/><text x="16" y="60" fill="#fff">x_t [1,d]</text>
<line x1="70" y1="55" x2="110" y2="55" stroke="#333" marker-end="url(#a)"/>
<rect x="110" y="35" width="120" height="40" fill="#fff" stroke="#333"/><text x="118" y="60">W_Q, W_K, W_V</text>
<line x1="230" y1="45" x2="300" y2="45" stroke="#333"/><text x="240" y="40">q_t</text>
<line x1="230" y1="65" x2="300" y2="110" stroke="#333"/><text x="240" y="100">k_t, v_t 追加</text>
<rect x="300" y="95" width="230" height="40" fill="#9dc3e6"/><rect x="530" y="95" width="25" height="40" fill="#f4b183"/>
<text x="305" y="120">KV 缓存：t 条旧 K/V（直接读，不重算）</text>
<rect x="300" y="30" width="200" height="30" fill="#fff" stroke="#333"/><text x="308" y="50">q_t · Kᵀ → softmax → ·V</text>
<line x1="400" y1="95" x2="400" y2="60" stroke="#333"/>
<text x="10" y="170">每层每个 token 存：K [kv_heads, head_dim] + V [kv_heads, head_dim]</text>
<text x="10" y="192">整模型：[layers, 2, batch, kv_heads, seq, head_dim]，随 seq 线性增长</text>
<defs><marker id="a" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6" fill="#333"/></marker></defs>
</svg>
<figcaption>decode 一步：只有新 token 过线性层；注意力读整个 KV 缓存并追加 1 条。</figcaption>
</figure>

整个模型的 KV 缓存通常组织成一个张量：

```
kv_cache: [layers, 2, batch, kv_heads, seq, head_dim]
           层数    K/V  并发序列  KV头数   已有token数  每头维度
```

`kv_heads` 小于 query 头数时叫分组查询注意力（Grouped-Query Attention，GQA）：几个 query 头共用一组 K/V，目的就是让这个张量变小。GQA、MLA 等压缩方法放在 [11 篇](11-kv-compression.md)。

### 2.2 每 token KV 字节数（全系列统一公式） {#kv-bytes-per-token}

缓存随序列长度线性增长。推导只需要数一个新 token 让缓存多出了什么：

1. 在一个有 KV 缓存的注意力层里，新 token 的 $k_t = x_t W_K$，$x_t$ 是 `[D]`，$W_K$ 是 `[D, H_kv·d_h]`，所以 $k_t$ 是 `[H_kv, d_h]`，共 $H_{kv} d_h$ 个元素；$v_t$ 同样大小。一层追加 $2 H_{kv} d_h$ 个元素。
2. 有 $L_{\text{attn}}$ 个这样的层，每层各自存一份（各层的 $W_K, W_V$ 不同，K/V 不能共享）。
3. 每个元素 $b$ 字节。

$$\text{每 token KV 字节} = L_{\text{attn}} \times 2 \times H_{kv} \times d_h \times b$$

这是全系列计算 KV 的唯一公式，其他篇（[07](07-serving-systems.md)、[11](11-kv-compression.md)、[16](16-quantization.md)）都引用这里。一条序列的 KV = 该值 × 序列长度 $T$；整机 KV = 再 × 并发序列数。

$$\text{bytes/token} = L_{\text{attn}} \times 2 \times H_{kv} \times d_h \times b$$

- $L_{\text{attn}}$：有 KV 缓存的层数（纯 Transformer 就是总层数；混合架构只算全注意力层）；
- $2$：K 和 V；
- $H_{kv}$：`num_key_value_heads`；$d_h$：`head_dim`；
- $b$：每个元素的字节数（BF16=2，FP8=1，NVFP4 约 0.5 再加缩放因子）。

**例 1：Qwen3-8B（稠密模型，从 [config.json](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) 读出）**：`num_hidden_layers=36`，`num_key_value_heads=8`，`head_dim=128`，BF16。

$$36 \times 2 \times 8 \times 128 \times 2 = 147{,}456 \text{ 字节} = 144\ \text{KiB/token}$$

32K token 的一条对话就是 4.5 GiB；同时服务 16 条就是 72 GiB，一张 H100 SXM（80 GB）连权重（约 16 GB）都放不下了。所以推理服务的并发数首先受 KV 缓存限制：显存扣掉权重后能放多少 token 的 KV，就能同时服务多少条序列。

**例 2：Qwen4-35B-A3B（2026-12 发布的 3:1 混合架构，从 [config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) 和 [arXiv 2612.17856](https://arxiv.org/abs/2612.17856) 读出）**：40 层里 `layer_types` 每 4 层只有 1 层 `full_attention`（共 10 层，用稀疏注意力 QSA），其余 30 层是 Gated DeltaNet 线性注意力，不存 KV，只存一个固定大小的状态。全注意力层 `num_key_value_heads=2`，`head_dim=256`：

$$10 \times 2 \times 2 \times 256 \times 2 = 20{,}480 \text{ 字节} = 20\ \text{KiB/token}$$

另外 30 层 GDN 每条序列固定占一块 60 MiB 的状态（FP32），与长度无关。部署分析论文的口径还加上了 QSA 索引器的压缩键（BF16 下合计 20,800 B/token），以及 NVFP4 KV 的数字；完整的每序列账本（状态 + KV、不同精度、H100 SXM 上能放几条）放在 [07 篇](07-serving-systems.md)。同样 32K token：Qwen4 只算 KV 是 $20\ \text{KiB} \times 32768 = 0.625$ GiB，约为 Qwen3-8B（4.5 GiB）的 1/7.2；加上 60 MiB 状态约 0.68 GiB，约 1/6.6。而 Qwen4 的总参数是 Qwen3-8B 的 4 倍多。2025–2026 年的新架构（Kimi Linear、Qwen3.8-Flash-Next/Qwen4、DeepSeek-V4）几乎都把"降低每 token KV 字节"作为首要设计目标，原因就在这里，细节见 [11](11-kv-compression.md)、[12](12-sparse-attention.md)、[13](13-linear-attention-hybrid.md)。

Llama-3.1-8B（32 层、8 个 KV 头、head_dim 128）作为简单参照：$32\times2\times8\times128\times2$ = 128 KiB/token，32K 一条 4 GiB，和 Qwen3-8B 同一量级（它和 Qwen4 的 KV 比正好是 4/0.625 = 6.4 倍）。

### 2.3 计算器

<div class="viz" id="kv-calc"></div>
<script src="/llm-fundamentals/assets/04-kv-calculator.js"></script>

试一试：选 Qwen3-8B、BF16、32K，先预测 batch 16 时 KV 占多少（16 × 4.5 GiB ≈ 77 GB），再看图核对。结果：batch 16 → KV 就占掉一张 H100 SXM（80 GB）的约 97%，加上约 16 GB 权重就放不下；切到 Qwen4-35B-A3B，batch 拉到 128 仍有余量。注意混合模型在短序列时"固定状态"反而是大头。

### 2.4 代码：有/无缓存两种生成，逐 token 对比

完整文件：[04_kv_cache.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/04_kv_cache.py)。模型是随机初始化的 8 层小 GPT（26.7M 参数，8 个 query 头、2 个 KV 头）。关键在注意力层多接收一个 `kv` 参数，把新 K/V 拼在缓存后面，并用绝对位置 `pos0` 做因果掩码：

```python
def forward(s, x, kv=None, pos0=0):
    # x: [B, T, d_model]; kv: (k, v) 各 [B, kv_heads, S_past, head_dim]
    q = s.wq(x).view(B, T, H, hd).transpose(1, 2)      # [B, H, T, hd]
    k = s.wk(x).view(B, T, Hkv, hd).transpose(1, 2)    # [B, Hkv, T, hd]
    v = s.wv(x).view(B, T, Hkv, hd).transpose(1, 2)
    if kv is not None:
        k = torch.cat([kv[0], k], dim=2)               # [B, Hkv, S_past+T, hd]
        v = torch.cat([kv[1], v], dim=2)
    kk = k.repeat_interleave(H // Hkv, dim=1)          # GQA：KV 头复制给对应的 query 头
    vv = v.repeat_interleave(H // Hkv, dim=1)
    att = (q @ kk.transpose(-1, -2)) / math.sqrt(hd)   # [B, H, T, S]
    qi = torch.arange(T)[:, None] + pos0               # 新 token 的绝对位置
    att = att.masked_fill(torch.arange(S)[None] > qi, float("-inf"))
    return s.wo((att.softmax(-1) @ vv).transpose(1, 2).reshape(B, T, -1)), (k, v)
```

生成函数分两段：**prefill** 把整段 prompt 一次喂进去，填满缓存并得到第一个 token；**decode** 每步只喂 1 个 token。

```python
logits, cache = model(prompt)                    # prefill: [B, P] 一次算完
nxt = logits[:, -1].argmax(-1, keepdim=True)
for i in range(n_new - 1):                       # decode: 每步 [B, 1]
    logits, cache = model(nxt, cache, pos0=P + i)
    nxt = logits[:, -1].argmax(-1, keepdim=True)
```

在 M1（MPS，FP32）上的真实输出：

```
device=mps  params=26.7M  layers=8 heads=8 kv_heads=2 head_dim=64
KV bytes/token (fp32) = 8*2*2*64*4 = 8192 B
[正确性] prompt=128 new=256: 两种生成 token 完全一致 = True; 不一致位置数 = 0
[速度] no-cache 6.696s (38.2 tok/s)   kv-cache 2.528s (101.3 tok/s)   加速 2.65x
```

这些耗时在同一台 M1 上随后台负载波动很大（复核时三次重跑的加速比分别是 1.5、1.8、3.0 倍），你的数字会不同；"两种生成完全一致"则每次都成立。

256 个 token 完全一致，说明缓存只是省计算，不改变数学结果（用 FP32 是为了逐位可比；BF16 下两条路径的加法顺序不同，偶尔会在概率几乎相等的位置选出不同 token）。加速只有 2–3 倍而不是理论上的几十倍，因为这个模型太小：每步的时间主要是 kernel 启动和 Python 开销，不是计算量。序列越长、模型越大，差距越大（练习 1）。

## 3. prefill 和 decode：两种完全不同的负载

<div class="viz" id="pd-timeline"></div>
<script src="/llm-fundamentals/assets/04-prefill-decode.js"></script>

试一试：把 prompt 长度调大 4 倍，预测 TTFT 和每个 decode 步各变多少（prefill 近似线性变长，decode 步几乎不变），再看图核对。

同一个模型，两个阶段的矩阵乘形状不同：

| 阶段 | 线性层输入 | 每读一遍权重做多少计算 | 瓶颈 |
|---|---|---|---|
| prefill | `[P, d]`，P 是 prompt 长度（几百到几十万） | P 个 token 共享一次权重读取 | 算力（compute-bound） |
| decode | `[B, d]`，B 是并发序列数（常见 1–256） | 每个 token 都要把全部权重读一遍 | 显存带宽（memory-bandwidth-bound） |

为什么 decode 受带宽限制：生成一个 token 要把每层的权重矩阵从显存读到计算单元，做的乘加只有"权重元素数 × 2 × B"次。B=1 时每读 2 字节（BF16）只做 2 次浮点运算，即 1 FLOP/字节；而 H100 SXM 的 BF16 稠密算力 989 TFLOPS ÷ 显存带宽 3.35 TB/s ≈ 295 FLOP/字节（[05 篇](05-gpu-performance-model.md)称为拐点）。计算单元大部分时间在等数据。[05 篇](05-gpu-performance-model.md)用 roofline 模型把这件事量化。

本机实测（同一个 26.7M 模型，处理 128 个 token）：

```
[prefill vs decode] 128 个 token：一次 prefill 14.6 ms (8778 tok/s)；逐个 decode 1372.7 ms (93 tok/s)
```

同样 128 个 token，一次并行比逐个快 94 倍。decode 的计算量并不大，慢在每步都要付一次完整的"读权重 + 启动几十个 kernel"的固定成本。

**批处理是 decode 唯一的免费午餐**：多条序列一起 decode，权重读一次给 B 个 token 用。实测：

```
[batch] decode 64 步（prompt=128）：
  batch=  1  每步  12.68 ms  吞吐       79 tok/s
  batch=  4  每步  13.91 ms  吞吐      288 tok/s
  batch= 16  每步  24.48 ms  吞吐      654 tok/s
  batch= 64  每步 106.67 ms  吞吐      600 tok/s
```

（复核重跑时 batch=1/4/16/64 每步为 9.6/10.4/24.4/82.7 ms，趋势相同。）batch 从 1 到 4，每步时间几乎不变，吞吐涨 3.6 倍；到 16 以后每步时间开始明显增长（M1 的算力有限，加上注意力部分读 KV 的量随 batch 线性增长），吞吐增长明显放缓（上面这次 batch=64 的吞吐比 16 略低，复核重跑时 batch=64 仍略高于 16，约 770 vs 660 tok/s；是否回落取决于机器负载）。

## 4. 指标：TTFT、TPOT、吞吐

推理服务的三个核心指标（定义与 vLLM benchmark 和 2612.17856 一致）：

- **首 token 延迟（Time To First Token，TTFT）**：从发出请求到收到第一个生成 token。主要由排队 + prefill 决定，随 prompt 长度增长。
- **每输出 token 时间（Time Per Output Token，TPOT）**：第一个 token 之后，平均每个 token 的间隔，$\text{TPOT} = \frac{\text{总延迟} - \text{TTFT}}{\text{输出 token 数} - 1}$。逐个间隔叫 **token 间延迟（Inter-Token Latency，ITL）**，看它的 p99 能发现卡顿。
- **吞吐（throughput）**：整机每秒输出的 token 数，决定每百万 token 的成本。

它们的 tradeoff 由第 3 节的批处理实验直接给出：batch 越大，吞吐越高，但每步更慢（TPOT 变差），新请求的 prefill 还会插进 decode 批里拖慢所有人。真实数字（Qwen4-35B-A3B，单张 H100 NVL（94 GB、3.9 TB/s），vLLM，[2612.17856](https://arxiv.org/abs/2612.17856)）：单请求输出 222 tok/s（不开 MTP），并发 64 时峰值 3,049 tok/s——吞吐涨 14 倍，单用户速度明显下降。同一篇报告 8K prompt 的 TTFT p50 为 228 ms，32K 为 998 ms（开 MTP-3）。服务系统怎么调度 prefill 和 decode（连续批处理、分块 prefill、PD 分离）在 [07 篇](07-serving-systems.md)。

## 5. 采样：从概率分布里挑 token

模型输出的是 logits（未归一化的分数），`softmax` 之后才是概率。挑 token 的规则叫**采样（sampling）**，它不改变模型，只改变每一步从分布里怎么取：

- **贪心（greedy）**：取概率最大的。确定性，适合评测和代码补全，但长文本容易重复。
- **温度（temperature）** $\tau$：先算 $\mathrm{softmax}(z/\tau)$。$\tau<1$ 让分布更尖，$\tau>1$ 更平（全系列用 $T$ 表示序列长度，温度一律写 $\tau$）。
- **top-k**：只保留概率最高的 k 个，其余置零后重新归一化。
- **top-p（nucleus）**：按概率从高到低累加，保留累计概率刚达到 p 的最小集合。候选数随分布形状自适应。
- **min-p**（[Nguyen et al., arXiv 2407.01082](https://arxiv.org/abs/2407.01082)）：丢掉概率小于 $p_{\min} \times p_{\max}$ 的 token。模型越自信（$p_{\max}$ 大），截得越狠。

```python
def sample(logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0):
    # logits: [B, V]
    if temperature == 0:
        return logits.argmax(-1, keepdim=True)
    logits = logits / temperature
    if top_k > 0:
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = logits.softmax(-1)                                  # [B, V]
    if min_p > 0:
        probs = probs.masked_fill(probs < min_p * probs.max(-1, keepdim=True).values, 0)
    if top_p < 1.0:
        sp, si = probs.sort(-1, descending=True)
        sp = sp.masked_fill(sp.cumsum(-1) - sp > top_p, 0)    # 保留到首次累计 >= top_p
        probs = torch.zeros_like(probs).scatter(-1, si, sp)
    return torch.multinomial(probs / probs.sum(-1, keepdim=True), 1)
```

在一个 8 个 token 的玩具分布上各抽 2000 次的真实经验分布：

```
softmax       = [0.452, 0.274, 0.166, 0.061, 0.022, 0.014, 0.008, 0.003]
greedy        = [1.0,   0.0,   0.0,   0.0,   0.0,   0.0,   0.0,   0.0]
τ=0.5         = [0.674, 0.219, 0.086, 0.018, 0.003, 0.0,   0.0,   0.0]
top_k=3       = [0.507, 0.294, 0.198, 0.0,   0.0,   0.0,   0.0,   0.0]
top_p=0.9     = [0.461, 0.289, 0.185, 0.064, 0.0,   0.0,   0.0,   0.0]
min_p=0.1     = [0.49,  0.276, 0.175, 0.058, 0.0,   0.0,   0.0,   0.0]
```

生产里通常组合使用，由模型发布方在模型卡给出推荐值；2612.17856 的实验就按 Qwen4 模型卡的 thinking 模式设定（top-p 0.95、top-k 20）。推理引擎里采样在 GPU 上对整个 batch 一起做，`sort` 在 V=248K 时不便宜，所以实现会先做 top-k 再在小集合上做 top-p。

## 6. 投机解码：一次前向确认多个 token

### 6.1 为什么可行

decode 受带宽限制，意味着大模型一次前向处理 1 个 token 和处理 5 个 token 的时间几乎一样（权重都只读一遍）。如果能先"猜"出接下来几个 token，再让大模型**一次前向**同时检查它们，就能一步产出多个 token。

**投机解码（speculative decoding）**（[Leviathan et al., ICML 2023, arXiv 2211.17192](https://arxiv.org/abs/2211.17192)）：

1. 小的**草稿模型（draft model）** $M_q$ 自回归地猜 $\gamma$ 个 token，给出每个位置的分布 $q(x)$；
2. 大的**目标模型（target model）** $M_p$ 把这 $\gamma$ 个 token 一次前向（像小型 prefill），得到每个位置的 $p(x)$；
3. 从左到右逐个检查：草稿 token $x$ 以概率 $\min\!\left(1, \frac{p(x)}{q(x)}\right)$ 接受；一旦拒绝，从修正分布 $\mathrm{norm}(\max(0, p - q))$ 重新采一个 token 并丢弃后面的草稿；如果全部接受，再从 $M_p$ 的最后一个位置免费多采一个。

论文证明这样采出的 token 分布和直接从 $M_p$ 采样**完全相同**（附录 A.1：接受部分贡献 $\min(p,q)$，拒绝后重采部分贡献 $p - \min(p,q)$，相加正好是 $p$）。所以它是无损加速，不是近似。

### 6.2 加速比公式

设每个草稿 token 被接受的概率平均为 $\alpha$（论文证明 $\alpha = \mathbb{E}[\sum_x \min(p(x), q(x))]$，即两个分布的重叠面积），并假设各位置独立。一轮能产出的期望 token 数是一个截断几何分布的期望：

$$\mathbb{E}[\text{tokens/轮}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$$

再设 $c$ 是草稿模型一次前向与目标模型一次前向的耗时比。一轮成本是 $c\gamma + 1$ 个目标前向，所以墙钟加速比（论文 Theorem 3.8）：

$$\text{speedup} = \frac{1 - \alpha^{\gamma+1}}{(1-\alpha)(c\gamma + 1)}$$

代数字：$\alpha = 0.8$、$\gamma = 3$、$c = 0.05$ → 每轮期望 $\frac{1-0.8^4}{0.2} = 2.95$ 个 token，加速 $2.95 / 1.15 = 2.57$ 倍。$\alpha$ 掉到 0.6 时只有 $2.18/1.15 = 1.90$ 倍。论文在 T5-XXL 上实测 2–3 倍。两个隐含前提要记住：目标模型验证 $\gamma+1$ 个 token 的时间要接近验证 1 个的时间（只在带宽受限、batch 小时成立）；草稿模型要足够便宜。**高并发时 GPU 已经被批处理喂饱，投机解码会抢算力，反而可能降低吞吐。**

### 6.3 MTP：草稿模型长在主模型身上

另找一个小模型做草稿，词表要一致、分布要接近，维护成本高。2025–2026 年的主流做法是**多 token 预测（Multi-Token Prediction，MTP）**：训练时在主模型后面加一个小模块，学习预测再往后一个 token；推理时直接拿它当草稿。

DeepSeek-V3 技术报告（[arXiv 2412.19437](https://arxiv.org/abs/2412.19437) §2.2）的结构：第 $k$ 个 MTP 模块包含与主模型**共享**的 embedding 和输出头，加一个独立的 Transformer 块和一个投影矩阵 $M_k \in \mathbb{R}^{d \times 2d}$。它把主模型在位置 $i$ 的最后隐状态 $h_i$（shape `[d]`）和第 $i+k$ 个 token 的 embedding 分别做 RMSNorm、拼接成 `[2d]`，乘 $M_k$ 回到 `[d]`，过 Transformer 块再过共享输出头，得到第 $i+k+1$ 个 token 的分布。训练时它是一个附加损失；报告的首要目的是提升训练效果，推理时可用于投机解码。报告 §5.4.3：第二个 token 的接受率在 85%–90%，解码 TPS 提升到 1.8 倍。用上面的公式检验：$\gamma=1$、$\alpha=0.85$ 时每轮期望 $1+\alpha = 1.85$ 个 token，与 1.8 倍吻合（MTP 模块只有一层，$c$ 很小）。

这种设计已经成为发布标配：DeepSeek-V4-Flash 的 config 里 `num_nextn_predict_layers=1`；Qwen4-35B-A3B 的 config 里 `mtp_num_hidden_layers=1`。2612.17856 在单张 H100 NVL 上测得：MTP 让单用户速度提升 15%–88%（vLLM、SGLang、TokenSpeed），但并发 64、固定长度负载时 vLLM 吞吐反而下降 15%；推荐配置的 3 个草稿 token 在所有测量格子里都没有比 2 个更快。这正好印证了 6.2 的两个前提。

### 6.4 EAGLE

EAGLE（[Li et al., arXiv 2401.15077](https://arxiv.org/abs/2401.15077)）是给**已经训练好、没有 MTP 头**的模型外挂草稿的方法：只训练一个很小的草稿头，它在目标模型倒数第二层的特征空间做自回归，并且把"已经采样出的下一个 token"一起作为输入，以消除特征预测的不确定性。论文摘要报告 LLaMA2-Chat 70B 上延迟加速 2.7–3.5 倍，且输出分布不变。vLLM 文档（[Speculative Decoding](https://docs.vllm.ai/en/latest/features/spec_decode.html)）把 EAGLE、MTP、草稿模型列为延迟收益最大的方法，n-gram 和 suffix decoding 收益较小但高峰期不额外占算力。

## 7. 权重量化（简述）

只记一条：decode 的时间 ≈ 每步读的字节数 / 带宽，所以权重从 BF16（2 字节）降到 FP8（1 字节）或 4 比特，单用户 decode 上限约翻倍或翻四倍，省下的显存还能给 KV 缓存。2026 年的前沿模型直接以低精度发布：DeepSeek-V4-Flash 的 [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json) 里权重是 FP8（每 128×128 块一个缩放因子），专家权重是 FP4；Qwen4-35B-A3B 在 2612.17856 中以 FP8 权重（39.7 GB）+ NVFP4 KV 部署。格式（INT8/INT4、FP8、NVFP4/MXFP4）、缩放粒度、精度代价和 kernel 支持见 [16 量化与低精度](16-quantization.md)；KV 缓存量化见 [11](11-kv-compression.md)。

<div class="callout prod"><strong>生产中怎么做：</strong>
<ul>
<li>KV 缓存按固定大小的页（block）分配，而不是为每条序列预留连续的 <code>[seq_max]</code> 空间（vLLM PagedAttention），并在请求间复用相同前缀的页（前缀缓存）。2612.17856 测得前缀缓存在共享前缀负载上把吞吐提高 2.5 倍。见 07 篇（推理服务系统，<a href="/llm-fundamentals/serving-systems/">链接</a>）。</li>
<li>引擎启动时先用剩余显存算出 KV 池能装多少 token，以此限制并发。2612.17856 记录：vLLM 在 Qwen4 上开 MTP-3 时池容量 3.01M token，不开 5.65M token——MTP 自己也要 KV。</li>
<li>KV 精度主要是容量选择：同一报告中 NVFP4/FP8/BF16 KV 的 decode 吞吐只差几个百分点，NVFP4 池能装 BF16 的 2.1 倍 token。</li>
<li>MTP 默认开，但高并发、长固定输出的负载应在自己的流量上实测后再决定是否保留。</li>
<li>新模型（Qwen4、Kimi Linear、DeepSeek-V4）用混合/稀疏/压缩注意力把每 token KV 降一个数量级，长上下文推理的瓶颈因此从"装不下"转向"读得慢"。</li>
</ul></div>

## 读论文时怎么定位

推理这一层的改进论文基本落在三类：

1. **减少每 token 要读/存的字节**：KV 压缩、量化、稀疏注意力、线性注意力。先算它把 bytes/token 降了多少、精度掉多少；再看它是否需要重新训练（训练后即插即用 vs 需要继续预训练），以及有没有 vLLM/SGLang 的 kernel。DeepSeek-V4、Qwen3.8-Flash-Next 这类改架构的方案只有新模型能用。
2. **一步产出多个 token**：投机解码、MTP、EAGLE、并行解码。先找报告里的接受率 $\alpha$ 和 $c$，用 6.2 的公式复算；再看它测的是 batch=1 还是高并发——大多数论文只报 batch=1 的加速。
3. **调度**：prefill/decode 怎么共享或分离 GPU。看它优化的是 TTFT、TPOT 还是吞吐，用的什么负载（固定长度合成负载 vs 真实对话），以及 SLO 怎么定义。

判断离生产多远：是否已合入 vLLM/SGLang 主线；是否有官方模型直接带这个结构（例如 config 里出现 `num_nextn_predict_layers`）。

## 动手练习

**练习 1：缓存收益随长度变化。** 把 `04_kv_cache.py` 里的 `P` 改成 512、`N` 改成 256（总长不超过 `max_seq=1024`）。**预期：**加速比明显大于 P=128 时。本机实测 no-cache 12.1 s、kv-cache 2.69 s，约 4.5 倍；M1 上随负载波动，落在 3–6 倍都算正常。

<details markdown="1"><summary>参考解答</summary>无缓存版第 i 步要对 P+i 个 token 做完整前向，N 步总 token 数是 $NP + N^2/2$；有缓存版总共只算 $P + N$ 个 token 的线性层。N=256 时：P=128 为 $32768+32768=65536$，P=512 为 $131072+32768=163840$，无缓存版的计算量涨 2.5 倍，而有缓存版只从 384 涨到 768 个 token，且它每步的时间主要是启动开销，几乎不变。所以加速比从约 2–3 倍升到约 4.5 倍。</details>

**练习 2：手算 KV。** 用 Qwen3-8B 的 config 算：一张 H100 SXM（80 GB）去掉约 16.4 GB 权重，按 32K 上下文能同时服务几条？再对 Qwen4-35B-A3B（NVFP4 KV 5.9 KiB/token + 每序列 60 MiB GDN 状态，FP8 权重 39.7 GB）算 40,960 token 时的条数，与 2612.17856 里 vLLM 不开 MTP 的 138 条比较。**预期：**Qwen3-8B 13.2 条（取整 13）；Qwen4 约 130 条（±5）。

<details markdown="1"><summary>参考解答</summary>代码：[solutions/04_ex2_ex3.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/solutions/04_ex2_ex3.py)。真实输出：

```
Qwen3-8B: 147456 B/token, 32K 一条 4.50 GiB, 可并发 13.2 条
Qwen4 NVFP4: 40960 token 一条 0.289 GiB (KV 0.230 + GDN 0.059), 不计引擎预留上限 130 条（论文 vLLM 报告 138）
```

和 138 不完全相同的原因：论文里 vLLM 的显存利用率参数、激活预留、CUDA graph 预留、GDN 状态实际精度都和这里的粗算不同；论文的 138 条是在 H100 NVL（94 GB、3.9 TB/s）上测的，这里按 H100 SXM 的 80e9 字节粗算，所以偏少；量级一致即可。</details>

**练习 3：投机解码公式。** 在 $\alpha \in \{0.6, 0.8, 0.9\}$、$c \in \{0.02, 0.1\}$ 下扫 $\gamma = 1..8$，找最优 $\gamma$。**预期（精确值）：**$c=0.1, \alpha=0.6$ 最优 $\gamma=3$（1.67 倍）；$c=0.1, \alpha=0.8$ 最优 6（2.47 倍）；$c=0.02, \alpha=0.6$ 最优 6（2.17 倍）；其余三格最优在扫描上界 8。

<details markdown="1"><summary>参考解答</summary>同一个文件的输出：

```
c=0.02 alpha=0.6: gamma=1..8 -> 1.57 1.88 2.05 2.13 2.17 2.17 2.16 2.13 | best gamma=6 (2.17x)
c=0.02 alpha=0.8: gamma=1..8 -> 1.76 2.35 2.78 3.11 3.35 3.53 3.65 3.73 | best gamma=8 (3.73x)
c=0.02 alpha=0.9: gamma=1..8 -> 1.86 2.61 3.24 3.79 4.26 4.66 5.00 5.28 | best gamma=8 (5.28x)
c=0.1  alpha=0.6: gamma=1..8 -> 1.45 1.63 1.67 1.65 1.59 1.52 1.45 1.37 | best gamma=3 (1.67x)
c=0.1  alpha=0.8: gamma=1..8 -> 1.64 2.03 2.27 2.40 2.46 2.47 2.45 2.40 | best gamma=6 (2.47x)
c=0.1  alpha=0.9: gamma=1..8 -> 1.73 2.26 2.65 2.93 3.12 3.26 3.35 3.40 | best gamma=8 (3.40x)
```

$\alpha$ 越大、$c$ 越小，最优 $\gamma$ 越大。注意公式假设验证 $\gamma+1$ 个 token 和验证 1 个一样快；真实系统里这只在小批大小下成立，所以生产里 MTP 常用 1–3 个草稿 token。</details>

**练习 4：采样。** 构造 `logits = torch.tensor([[4., 3.5, 3., 2., 1., 0.5, 0., -1.]])`（就是上面 8 个 token 的玩具分布），在 $\tau \in \{1, 1.5, 3\}$ 下分别只开 `min_p=0.1` 和只开 `top_p=0.9`，数保留的候选数（概率 > 0 的 token 数）。**预期（精确值）：**$\tau=1$ 时 4 / 4；$\tau=1.5$ 时 5 / 5；$\tau=3$ 时 min-p 8、top-p 7。

<details markdown="1"><summary>参考解答</summary>

```python
for t in (1.0, 1.5, 3.0):
    p = (z / t).softmax(-1)                                  # [1, 8]
    mp = int((p >= 0.1 * p.max()).sum())
    sp, _ = p.sort(descending=True)
    tp = int(((sp.cumsum(-1) - sp) <= 0.9).sum())
```

本机真实输出：

```
tau=1.0: probs=[0.452, 0.274, 0.166, 0.061, 0.022, 0.014, 0.008, 0.003] min_p=0.1 keeps 4, top_p=0.9 keeps 4
tau=1.5: probs=[0.353, 0.253, 0.181, 0.093, 0.048, 0.034, 0.025, 0.013] min_p=0.1 keeps 5, top_p=0.9 keeps 5
tau=3.0: probs=[0.238, 0.201, 0.17, 0.122, 0.087, 0.074, 0.063, 0.045] min_p=0.1 keeps 8, top_p=0.9 keeps 7
```

这个结果说明：min-p 的阈值是相对 $p_{\max}$ 的，温度把分布压平时它也会放进更多 token，在这个 8 词的小分布上甚至比 top-p 放得更宽。不能从这个玩具例子推出"min-p 总是更紧"；两者在真实大词表分布上的对比要看 min-p 论文的实验。</details>

## 自检：你现在应该能

- 不看本文，从 `config.json` 的 `num_hidden_layers`、`num_key_value_heads`、`head_dim` 写出每 token KV 字节，并算出 Qwen3-8B BF16 是 147,456 字节。
- 说出 decode 线性层的算术强度约等于批大小 B，并用 295 FLOP/字节解释为什么 B=1 时 H100 SXM 的算力大部分闲着。
- 给定 TTFT、总延迟和输出 token 数，算出 TPOT。
- 给定 $\alpha$、$\gamma$、$c$，算出投机解码的期望加速比，并说出它在高并发下失效的原因。
- 解释为什么 query 不需要缓存。

## 延伸阅读

- Karpathy，nanoGPT `model.py` 中的 `generate()`：<https://github.com/karpathy/nanoGPT/blob/master/model.py>
- Leviathan, Kalman, Matias, *Fast Inference from Transformers via Speculative Decoding*，arXiv 2211.17192：<https://arxiv.org/abs/2211.17192>
- Li et al., *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*，arXiv 2401.15077：<https://arxiv.org/abs/2401.15077>
- DeepSeek-AI, *DeepSeek-V3 Technical Report*（§2.2 MTP，§5.4.3 接受率），arXiv 2412.19437：<https://arxiv.org/abs/2412.19437>
- *Qwen4-35B-A3B on One H100: A Deployment-Centric Analysis*，arXiv 2612.17856：<https://arxiv.org/abs/2612.17856>
- Nguyen et al., *Turning Up the Heat: Min-p Sampling*，arXiv 2407.01082：<https://arxiv.org/abs/2407.01082>
- vLLM 文档 · Speculative Decoding：<https://docs.vllm.ai/en/latest/features/spec_decode.html>
- 模型配置：[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)、[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)、[DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json)
