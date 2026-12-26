---
title: KV 压缩：GQA、MLA、KV 量化与 DeepSeek-V4 的 CSA/HCA
desc: 每个 token 的 KV 缓存占多少字节；GQA、MLA、CSA/HCA 分别从「头数」「维度」「序列长度」三个方向把它压小；KV 量化；在 1M 上下文下各方法实际要多少显存。
date: 2026/12/26
---

## 这一篇解决什么问题

decode 阶段每生成一个 token 都要把整段历史的 K、V 从显存读一遍（见 [04 篇](04-inference-kv-cache.md)），KV 缓存（Key-Value Cache，KV Cache）的大小直接决定能并发多少请求、能支持多长上下文。2026 年的前沿模型用三种手段把它压小：减少 KV 头数（MQA/GQA）、把 K/V 压成一个低维潜向量（MLA）、沿序列方向把多个 token 压成一条（DeepSeek-V4 的 CSA/HCA），再叠加低精度存储。读完你能：

- 用一个公式算任何模型的「每 token KV 字节数」，并核对 config；
- 解释 MLA 推理时为什么可以不展开 K/V（权重吸收），并跑通数值验证；
- 说清 MLA 的「MQA 模式」为什么是 1 个 576 维的 KV 头；
- 说清 CSA/HCA 每层存什么、压缩比是多少、哪些数字来自报告、哪些是估算，以及 DSA 的索引器怎么选 top-k；
- 选 KV 精度（BF16/FP8/NVFP4）时知道代价在哪里。

**预计用时：** 全篇约 4.5 小时（阅读 2 + 动手 2.5）；两周核心路线只读其中一部分，见 [00 篇路线图](00-overview.md)。前置：[04 篇](04-inference-kv-cache.md)、[10 篇的 RoPE](10-positional-encoding-long-context.md)。

## 1. 每 token KV 字节数

对标准注意力，每个注意力层、每个 token 要缓存 K 和 V 各一份，每份是「KV 头数 × head_dim」个数。本系列统一用这个公式（推导见 [04 篇](04-inference-kv-cache.md)）：

$$\text{每 token KV 字节} = L_\text{attn} \times 2 \times H_{kv} \times d_h \times b$$

- $L_\text{attn}$：有 KV 缓存的注意力层数（纯 transformer 就是 `num_hidden_layers`；混合架构只数注意力层）；
- $2$：K 和 V；
- $H_{kv}$：KV 头数（config 的 `num_key_value_heads`）；
- $d_h$：每头维度（`head_dim`）；
- $b$：每元素字节数，BF16=2、FP8=1、FP4=0.5（不含缩放因子）。

总量再乘上下文长度 $T$ 和并发请求数。1M token 时，「每 token 几十 KB」就变成「每请求几十 GB」。MLA 和 CSA/HCA 不符合「K、V 各一份」的前提，下面会给它们各自的公式。

## 2. 背景：MHA → MQA → GQA

后面的 MLA 和 CSA 都会以「MQA」的形式运行，所以先把三者定义清楚。设 query 头数 $H$、KV 头数 $H_{kv}$：

- 标准多头注意力（Multi-Head Attention，MHA）：$H_{kv}=H$，每个 query 头配一组自己的 K/V。缓存 shape `[B, H, T, d_h]` ×2。
- 多查询注意力（Multi-Query Attention，MQA，[Shazeer 2019](https://arxiv.org/abs/1911.02150)）：$H_{kv}=1$，所有 query 头共用一组 K/V。缓存 `[B, 1, T, d_h]` ×2，缩小为 $1/H$，但质量下降。
- 分组查询注意力（Grouped-Query Attention，GQA，[Ainslie et al. 2023](https://arxiv.org/abs/2305.13245)）：$1<H_{kv}<H$，$H$ 个 query 头分成 $H_{kv}$ 组，每组共享一组 K/V。

kernel 角度的要点：$H_{kv}$ 越小，同一块 K/V 被越多 query 头复用，decode 时每读 1 字节 KV 做的计算越多（算术强度越高，见 [05 篇](05-gpu-performance-model.md)）。论文结论是 GQA 质量接近 MHA、速度接近 MQA，并且可以用约 5% 的原预训练计算量把 MHA 检查点「增量训练（uptrain）」成 GQA。

```python
k = (x @ Wk).view(B, S, n_kv, hd).transpose(1, 2)   # [B, n_kv, S, hd]  只缓存这个
v = (x @ Wv).view(B, S, n_kv, hd).transpose(1, 2)   # [B, n_kv, S, hd]
k = k.repeat_interleave(n_q // n_kv, dim=1)         # [B, n_q, S, hd]  计算时广播，不存
```

```
[GQA] n_q=8, n_kv=8: out (1, 16, 512)，每 token 每层缓存 2*8*64=1024 个数
[GQA] n_q=8, n_kv=2: out (1, 16, 512)，每 token 每层缓存 2*2*64=256 个数
[GQA] n_q=8, n_kv=1: out (1, 16, 512)，每 token 每层缓存 2*1*64=128 个数
```

GQA 是非 DeepSeek 系稠密模型的默认选择。以 Llama-3.1-8B 作参考（32 层、8 个 KV 头、head_dim 128）：BF16 每 token 128 KiB（131,072 字节，逐项推导见 [04 篇](04-inference-kv-cache.md#kv-bytes-per-token)）。DeepSeek-V4 报告也用「BF16 GQA8、head_dim 128」作为比较基线。

## 3. 主线一：MLA（DeepSeek-V2/V3/V3.2、Kimi K2 系列）

多头潜在注意力（Multi-head Latent Attention，MLA）的思路：不缓存每个头的 K、V，只缓存一个所有头共享的低维向量 $c^{KV}$，需要时再用矩阵把它「展开」成每头的 K、V。

### 3.1 结构与 shape

以 DeepSeek-V3 的 [config](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) 为例（已核对：`hidden_size` 7168，`num_attention_heads` 128，`kv_lora_rank` 512，`qk_nope_head_dim` 128，`qk_rope_head_dim` 64，`v_head_dim` 128，`q_lora_rank` 1536，61 层）。对第 $t$ 个 token 的输入 $h_t$（`[7168]`）：

$$c^{KV}_t = W^{DKV} h_t \;\in \mathbb{R}^{512},\qquad k^C_{t,i} = W^{UK}_i c^{KV}_t \in \mathbb{R}^{128},\qquad v_{t,i} = W^{UV}_i c^{KV}_t \in \mathbb{R}^{128}$$

此处沿用论文的列向量写法，W 为 [out,in]；按本系列行向量写法即 $c^{KV}_t=h_tW^{DKV}$，$W^{DKV}$: `[7168, 512]`。

- $W^{DKV}$：下投影（down），`[512, 7168]`；
- $W^{UK}_i$、$W^{UV}_i$：第 $i$ 个头的上投影（up），各 `[128, 512]`，共 128 个头。

**缓存里只存 $c^{KV}_t$**（512 个数），而不是 128 头 × (128+128) 个数。注意 DeepSeek-V3 config 里 `num_key_value_heads` 写的是 128（展开后的头数），直接套第 1 节公式会得到 MHA 的数字，算 MLA 时要用下面的 $(d_c+d_R)$。

### 3.2 解耦 RoPE

RoPE 要对 key 按位置旋转（[10 篇](10-positional-encoding-long-context.md)）。如果直接旋转 $k^C$，旋转矩阵夹在 $W^{UK}$ 和 query 之间，下面的「吸收」就做不成了。DeepSeek-V2 论文（2.1.3 节）的解法是**另开一小段维度专门带位置**：

$$k^R_t = \text{RoPE}(W^{KR} h_t) \in \mathbb{R}^{64}\ \text{(所有头共享)},\qquad k_{t,i} = [k^C_{t,i};\,k^R_t]$$

query 同样拼上每头 64 维的 $q^R_{t,i}$。所以每层每 token 缓存 $d_c+d_R=512+64=576$ 个数（config：`kv_lora_rank` 512 + `qk_rope_head_dim` 64）：

$$\text{MLA 每 token KV 字节}=L_\text{attn}\times(d_c+d_R)\times b=61\times576\times2=70{,}272\ \text{(BF16)}$$

没有「×2」：K 和 V 都从同一个 $c^{KV}$ 来。

### 3.3 权重吸收：推理时不展开 K/V

注意力分数里，内容部分是 $q^C_{t,i}{}^\top k^C_{j,i} = q^C_{t,i}{}^\top W^{UK}_i c^{KV}_j = (W^{UK}_i{}^\top q^C_{t,i})^\top c^{KV}_j$。矩阵乘法可以换括号：先把 query 乘 $W^{UK}_i{}^\top$ 变成 512 维，再直接和缓存的 $c^{KV}_j$ 点积。V 一侧同理：先对 $c^{KV}$ 做注意力加权和，再乘 $W^{UV}_i$（可以并入输出矩阵 $W^O$）。DeepSeek-V2 原文：「$W^{UK}$ can be absorbed into $W^Q$, and $W^{UV}$ can be absorbed into $W^O$」。

<figure>
<svg viewBox="0 0 640 210" style="width:100%">
<g font-size="12">
<rect x="10" y="20" width="90" height="34" fill="#eef" stroke="#557"/><text x="22" y="42">h_t [7168]</text>
<rect x="150" y="20" width="110" height="34" fill="#fde" stroke="#a46"/><text x="158" y="42">c_KV [512] 缓存</text>
<rect x="150" y="70" width="110" height="34" fill="#fde" stroke="#a46"/><text x="158" y="92">k_R [64] 缓存</text>
<line x1="100" y1="37" x2="150" y2="37" stroke="#333" marker-end="url(#a)"/><line x1="100" y1="45" x2="150" y2="85" stroke="#333"/>
<text x="300" y="30" fill="#666">训练/prefill：展开</text>
<rect x="300" y="38" width="150" height="30" fill="#f6f6f6" stroke="#999"/><text x="306" y="58">K,V: 128头×128 [各 16384]</text>
<line x1="260" y1="50" x2="300" y2="52" stroke="#999"/>
<text x="300" y="130" fill="#666">decode：吸收</text>
<rect x="300" y="138" width="150" height="30" fill="#efe" stroke="#585"/><text x="306" y="158">q·W_UKᵀ → 128头×512</text>
<line x1="260" y1="40" x2="300" y2="150" stroke="#585"/>
<rect x="490" y="138" width="140" height="30" fill="#efe" stroke="#585"/><text x="496" y="158">对 c_KV 直接做注意力</text>
<line x1="450" y1="153" x2="490" y2="153" stroke="#585"/>
<text x="10" y="200">每层每 token 缓存 576 个数；若存展开的 K,V 则是 128×(192+128)=40960 个</text>
</g></svg>
<figcaption>MLA：只缓存 c_KV 与共享 RoPE key；decode 时把上投影吸收进 query 和输出，直接和潜向量做点积。</figcaption>
</figure>

[11_kv_compression.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/11_kv_compression.py) 里 `TinyMLA` 用缩小的尺寸（4 头、$d_c$=64、RoPE 16 维）实现两种写法。吸收版的核心：

```python
W_UK = s.W_UK.view(-1, s.H, s.dn).permute(1, 0, 2)   # [H, dc, dn]
q_lat = qn @ W_UK.transpose(-1, -2)                   # [H, S, dc]  把 W_UK 并进 query
logits = q_lat @ c.T + qr @ kr.T                      # [H, S, S]   直接和缓存的 c_KV 点积
p = softmax(logits / sqrt(dn + dr) + mask)
o_lat = p @ c                                         # [H, S, dc]  先在潜空间加权
o = o_lat @ W_UV                                      # [H, S, dv]  再展开（可并入 W_O）
```

真实输出：

```
[MLA] 非吸收 vs 吸收：max|diff| = 1.33e-15（float64），输出 (32, 256)
[MLA] 每 token 每层缓存 dc+dr = 80 个数；同尺寸 MHA 需 2*H*hd = 256
```

两种写法在 float64 下差 1e-15，即数学上相等。**代价：** 吸收后每个头和 576 维（512+64）向量做点积，而展开写法是 192 维（128+64），计算量约多 3 倍；decode 时 MLA 的算术强度因此更高（见 [05 篇](05-gpu-performance-model.md)），这在 decode 显存带宽受限时反而是好事；prefill 计算受限，生产里通常用展开写法。

DeepSeek-V2 报告：与 DeepSeek 67B 相比 KV 缓存减少 93.3%，最大生成吞吐提升到 5.76 倍。

### 3.4 MLA 的 MQA 模式：1 个 576 维的 KV 头

把吸收写法整理一下，就能看出它在 kernel 眼里是什么：

- 每个 query 头 $i$ 的有效 query 是 $[W^{UK}_i{}^\top q^C_{t,i};\ q^R_{t,i}]$，576 维；
- 所有头的有效 key 都是同一个 $[c^{KV}_j;\ k^R_j]$，576 维——**只有 1 个 KV 头**；
- value 是同一个 $c^{KV}_j$（就是缓存的前 512 维），注意力输出 512 维，再乘 $W^{UV}_i$ 回到 128 维。

所以 decode 时 MLA 就是一个 $H=128$、$H_{kv}=1$、$d_{qk}=576$、$d_v=512$ 的 MQA。缓存张量 shape 是 `[B, 1, T, 576]`，K 和 V 共用这一块显存（V 只读前 512 维）。DeepSeek-V3.2 报告附录 A 把这两种等价写法称为「MLA 的 MHA 模式」和「MQA 模式」：MHA 模式用于训练和 prefill，MQA 模式用于 decode。FlashMLA 的稀疏接口也按这个形态定义：`kv` 为 `[s_kv, h_kv, d_qk]`，`d_v` 只能是 512。

代码验证（`mqa_mode_demo()`，缩小尺寸 $d_c=64$、$d_R=16$、4 头）：

```
[MQA 模式] q (1, 4, 32, 80)，KV 缓存 (1, 1, 32, 80)，与非吸收版 max|diff| = 1.61e-15
```

这解释了上一节的「计算量多 3 倍」为什么在 decode 是好事：128 个 query 头共享 1 个 KV 头，每从显存读一个 576 维条目，要和 128 个 query 做点积。


## 4. 主线二：DeepSeek-V4 的 CSA 与 HCA

MLA 压的是每个 token 的维度，但 token 数不变：1M 上下文仍要存 1M 条。DeepSeek-V4（[arXiv 2606.19348](https://arxiv.org/abs/2606.19348)，2.3 节）沿**序列方向**压缩，两种层交错使用。

**压缩稀疏注意力（Compressed Sparse Attention，CSA）：**

1. 每个 token 先算出 KV 条目和一个压缩权重；每 $m$ 个 token 用 softmax 归一化后的权重（加可学习的位置偏置）加权求和成**一条**压缩 KV。相邻块的来源有重叠（每条实际来自 $2m$ 个 token），但条数仍是 $1/m$。
2. 再对压缩后的条目做 DeepSeek 稀疏注意力（DeepSeek Sparse Attention，DSA，V3.2 引入）：一个轻量的「闪电索引器（lightning indexer）」给每个 query 和每条压缩条目打分，选 top-k 条参与核心注意力。下面 4.1 节给出读懂本篇所需的最小定义。
3. 核心注意力是 **MQA**（第 2 节）：每条压缩 KV 同时充当 key 和 value，所有 query 头共用，形态和 3.4 节 MLA 的 MQA 模式相同（V4-Pro config：`num_key_value_heads` 1、`head_dim` 512）。

### 4.1 DSA 的最小定义：索引器打分 + top-k

这里只讲本篇需要的部分；StreamingLLM、Quest、MoBA、QSA 等其他选择方法以及 DSA 的训练细节见 [12 篇](12-sparse-attention.md)。

DeepSeek-V3.2 报告（[arXiv 2512.02556](https://arxiv.org/abs/2512.02556) 2.1 节式 1–2）的定义：对第 $t$ 个 query token 和它之前的第 $s$ 个条目，

$$I_{t,s}=\sum_{j=1}^{H^I} w^I_{t,j}\cdot\text{ReLU}\big(q^I_{t,j}\cdot k^I_s\big)$$

- $H^I$：索引器头数；$q^I_{t,j}$：[$d^I$]，第 $j$ 个索引器头的 query；$w^I_{t,j}$：标量权重；两者都由 $h_t$ 算出；
- $k^I_s$：[$d^I$]，索引器 key，所有索引器头共享，需要**和 KV 一起缓存**（这就是 4.2 节估算里每条 CSA 条目多出来的「索引器 key」）；
- 用 ReLU 是为了吞吐（报告原话），索引器可用 FP8 实现。V3.2 config：`index_n_heads` 64、`index_head_dim` 128、`index_topk` 2048。

然后每个 query 只取分数最高的 top-k 个条目做核心注意力：$u_t=\text{Attn}\big(h_t,\{c_s \mid I_{t,s}\in\text{Top-k}(I_{t,:})\}\big)$。

shape（单序列，$T$ 个条目，$H$ 个 query 头）：

| 张量 | shape | 说明 |
|---|---|---|
| 索引器 query $q^I$ / 权重 $w^I$ | `[T, H^I, d^I]` / `[T, H^I]` | 不缓存 |
| 索引器 key $k^I$ | `[T, d^I]` | 缓存 |
| 索引分数 $I$ | `[T, T]`（因果掩码） | 每个 query 对全部前缀打分 |
| 选中下标 | `[T, k]` | top-k |
| 核心注意力读取的 KV | `[T, k, d]` | 1 个 KV 头（MQA），所有 query 头共用同一组下标 |

在 V3.2 里条目是逐 token 的 MLA 潜向量；在 V4 的 CSA 里条目是每 $m=4$ 个 token 压成的一条，所以 V4-Pro top-k=1024 条覆盖约 4096 个原始 token 的范围。索引器每步仍要对全部条目打分（复杂度仍随长度线性增长），只是每次打分很便宜；核心注意力的读取量从「全部条目」降到 k 条。

`dsa_demo()` 用随机张量实现上面的流程，并和「完整 $T\times T$ 分数 + 只放行 top-k 的掩码」对照，真实输出：

```
[DSA] T=2048, top-k=128: idx (2048, 128)，kv_sel (2048, 128, 64)，稀疏 vs 掩码稠密 max|diff| = 1.55e-15
[DSA] 核心注意力每 query 读 128 条 KV（稠密为最多 2048 条）；索引器每 query 仍要对全部 2048 个 key 打分，但每个 key 只有 d_I=16 维、H_I=4 个头
```

### 4.2 HCA、滑窗与配置

**重压缩注意力（Heavily Compressed Attention，HCA）：** 压缩方式同 CSA，但压缩率 $m' \gg m$，不重叠，**不做稀疏选择**，对全部压缩条目做稠密注意力。

两者都另加一个**滑动窗口分支**：每个 query 还能看到最近若干个未压缩 token（因为它看不到自己所在压缩块内的其他 token），并使用可学习的注意力汇聚点（attention sink，[10 篇第 9 节](10-positional-encoding-long-context.md)）。

报告给出的配置（4.2.1 节，已核对；V4-Pro 一栏另与官方 [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json) 核对：`num_hidden_layers` 61、`head_dim` 512、`num_key_value_heads` 1、`qk_rope_head_dim` 64、`index_topk` 1024、`sliding_window` 128）：

| | DeepSeek-V4-Flash | DeepSeek-V4-Pro |
|---|---|---|
| 层数 / hidden | 43 / 4096 | 61 / 7168 |
| 前两层 | 纯滑动窗口 | HCA |
| 之后 | CSA、HCA 交错 | CSA、HCA 交错 |
| CSA 压缩率 $m$ / top-k | 4 / 512 | 4 / 1024 |
| HCA 压缩率 $m'$ | 128 | 128 |
| query 头数 / head_dim | 64 / 512 | 128 / 512 |
| 索引器 query 头数 / 维度 | 64 / 128 | 64 / 128 |
| 滑动窗口 | 128 | 128 |

存储格式（2.3.4 节）：KV 条目中 RoPE 的 64 维用 BF16，其余维度用 FP8，比纯 BF16 小近一半；索引器的注意力计算用 FP4。

报告的效果数字：1M 上下文下，V4-Pro 单 token 推理 FLOPs 是 V3.2 的 27%，KV 缓存是 V3.2 的 10%；V4-Flash 分别是 10% 和 7%。报告 2.3.4 节还给了一个和常见结构比的数字：以 BF16、8 个 KV 头、head_dim 128 的 GQA（GQA8）为基线，1M 上下文下 V4 系列的 KV 缓存约为基线的 **2%**。

**按 config 推算每 token 字节数**（作者估算，不是报告数字）。官方 config 的 `compress_ratios` 逐层给出压缩率：`[128, 128, 4, 128, 4, 128, …, 4, 0]`，共 62 项，前 61 项对应 61 个主干层（128 = HCA，4 = CSA），最后一个 0 是多 token 预测（Multi-Token Prediction，MTP）模块，只有滑窗。数一下：**30 层 CSA、31 层 HCA**。

- 每个 KV 条目 512 维：RoPE 的 64 维 BF16（2 字节），其余 448 维 FP8（1 字节），共 $64\times2+448\times1=576$ 字节；
- CSA 层每 4 个 token 存 1 个条目，外加 1 个 128 维的索引器 key。报告说索引器的 QK 路径做了 FP4 量化感知训练，这里按 FP4（0.5 字节）算，即 64 字节；
- HCA 层每 128 个 token 存 1 个条目；
- 滑窗每层固定 128 个未压缩 token，是每请求的常数（约 $128\times576\times61\approx4.5$ MB），1M 上下文下忽略。

按第 1 节的符号，每层的「每 token KV 字节」变成 $\frac{\text{条目字节}+\text{索引器 key 字节}}{m}$（CSA）或 $\frac{\text{条目字节}}{m'}$（HCA），再对层求和：

$$\underbrace{30\times\frac{576+64}{4}}_{\text{CSA}=4800} + \underbrace{31\times\frac{576}{128}}_{\text{HCA}\approx140} \approx 4940\ \text{字节/token}$$

代码输出：

```
   DeepSeek-V4-Pro 估算(30CSA+31HCA)           4,940 B/token        4.8 GiB / 1M tokens
   61 层 BF16 GQA8 基线                       249,856 B/token      244.0 GiB / 1M tokens
   V4-Pro 估算 / GQA8 基线 = 1.98%（报告 2.3.4 节：约 2%）
```

（代码里「1M tokens」取 $2^{20}$ 个 token。）这个估算和报告的「约 2%」吻合，说明上面的存储格式理解基本对。和 V3.2 比：V3（MLA）BF16 是 70,272 字节/token，V3.2 还多一个索引器 key，估算约为 V3.2 的 6–7%，报告说 10%，报告没有给出逐项算式（例如 V3.2 一侧按什么精度计），差距原因无法从原文确认。

注意官方开源的参考推理代码（`inference/model.py`）为了简单，KV 条目和索引器 key 都以 BF16 张量存放、只用低精度「模拟」量化（代码注释：「kv could also use fp8 format, though current implementation uses bf16」）。按它跑，实际显存会比上面的估算大；上面的数字对应的是报告描述的生产存储格式。

## 5. KV 量化

把 KV 从 BF16 存成更少的位数，和上面的结构改动可以叠加。

- **FP8：** 每数 1 字节，vLLM/SGLang 都支持（`--kv-cache-dtype fp8`），通常每个张量或每头一个缩放因子。
- **NVFP4 / INT4：** 每数 0.5 字节加分组缩放因子（NVFP4 是 NVIDIA 定义的 4 位浮点格式）。Qwen4-35B-A3B 的部署分析（[arXiv 2612.17856](https://arxiv.org/abs/2612.17856)）：该模型发布时就针对 NVFP4 KV 做过后训练；在单张 H100 上用 vLLM 测，NVFP4、FP8、BF16 三种 KV 的 decode 吞吐只差几个百分点，NVFP4 的 prefill 比 FP8 慢 5–9%，但同样显存能放下 2.1 倍于 BF16 的 token。也就是说 KV 精度主要是**容量**选择。
- **KIVI**（[Liu et al. 2024](https://arxiv.org/abs/2402.02750)）：分析发现 key 有少数固定通道数值特别大，所以 **K 按通道（per-channel）** 分组量化，**V 按 token（per-token）** 分组量化；2 bit 免调参，报告峰值显存（含权重）降 2.6 倍、吞吐提升 2.35–3.47 倍。

**跨层共享（cross-layer KV sharing）：** 相邻几层复用同一份 KV，再降低一个常数倍；目前主流前沿模型里用得少，更常见的是下面的混合架构。

**混合架构：** 大部分层换成不需要 KV 缓存的线性注意力，只在少数层保留注意力。Kimi Linear（[arXiv 2510.26692](https://arxiv.org/abs/2510.26692)）KDA 与 MLA 3:1 混合，KV 最多减 75%，1M 解码吞吐最高 6 倍；Qwen3.8-Flash-Next/Qwen4 用 Gated DeltaNet（GDN）与（稀疏）全注意力 3:1 混合。详见 [13 篇](13-linear-attention-hybrid.md)。

## 6. 横向对比

下表用代码中的计算器（BF16 除非注明；1M token 指单个请求）：

| 模型 / 方法 | 每 token | 1M token |
|---|---|---|
| DeepSeek-V3 若用 MHA（128 头，K 192 维 + V 128 维） | 4,997,120 B | 4880 GiB |
| Llama-3.1-8B 若用 MHA（32 头） | 524,288 B | 512 GiB |
| Llama-3.1-8B GQA（8 组） | 131,072 B | 128 GiB |
| Llama-3.1-8B GQA FP8 | 65,536 B | 64 GiB |
| DeepSeek-V3 MLA | 70,272 B | 68.6 GiB |
| Qwen4-35B-A3B（40 层中 10 层注意力，2 KV 头 × 256 维） | 20,480 B（不含 QSA 索引器 key；含则 20,800 B） | 20 GiB |
| DeepSeek-V4-Pro CSA/HCA（作者按 config 估算，混合精度） | ≈4,940 B | ≈4.8 GiB |

表中「1M token」= $2^{20}$ 个 token，GiB = $2^{30}$ 字节。注意各行模型规模不同：MLA 让一个 61 层、128 头的模型每 token KV 比 32 层的 8B GQA 模型还小。Qwen4-35B-A3B 的数字来自其部署分析（arXiv 2612.17856），它 3/4 的层是线性注意力，没有 KV；该论文按发布推荐的 NVFP4 存储算出约 5.9 KiB/token（含索引器 key）。另外 30 个 GDN 层每条序列有一块与长度无关的固定递归状态（FP32 约 60 MiB），推导见 [07 篇](07-serving-systems.md)。

下面的计算器可以自己改层数、头数、维度和 dtype。默认值是 61 层、head_dim 128、8 组，此时 GQA 行就是 V4 报告用的 GQA8 基线；CSA/HCA 行是按结构推算的近似。

试一试：把 dtype 从 BF16 改成 FP8，先预测 GQA 行从 244 KiB/token 变成多少（应减半为 122 KiB），再看图核对。

<div class="viz" id="kv-calculator-viz"></div>
<script src="/llm-fundamentals/assets/11-kv-calculator.js"></script>

<div class="callout prod"><strong>生产中怎么做：</strong>
<ul>
<li>DeepSeek 系与 Kimi K2 用 MLA；vLLM、SGLang 有专门的 MLA kernel（FlashMLA 等），decode 走吸收写法，prefill 走展开写法。</li>
<li>DeepSeek-V4 用 CSA/HCA 交错 + 滑窗 + KV 混合精度（RoPE 维 BF16、其余 FP8），报告还设计了异构 KV 缓存结构与落盘存储来复用共享前缀。</li>
<li>Qwen3.8-Flash-Next/Qwen4、Kimi Linear 用线性注意力 + 少量注意力层的 3:1 混合，大部分层没有随长度增长的 KV。</li>
<li>KV 精度：FP8 是默认安全选项；NVFP4 需要模型针对它做过训练或校准（如 Qwen4-35B-A3B），主要用来换容量。</li>
<li>GQA 仍是大多数稠密开源模型的默认值，常见 8 个 KV 头。</li>
</ul></div>

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>在 vLLM 上实测同一模型 BF16 / FP8 / NVFP4 KV 的最大并发和 decode 吞吐；对比 FlashMLA 吸收写法与展开写法的 decode 延迟。</div>

## 读论文时怎么定位

KV 压缩论文按「压缩哪个维度」分类：

1. **头数**（MQA/GQA 及其变体）：看质量和需不需要从头训练。
2. **每 token 维度**（MLA、低秩 KV）：看 RoPE 怎么处理（不解耦就吸收不了）、吸收后计算量是否变大。
3. **序列方向**（CSA/HCA、token 合并、KV 驱逐）：看是否保持因果、最近 token 怎么处理（滑窗）、是否需要稀疏选择，以及能否在 [PagedAttention](07-serving-systems.md) 的页结构里实现。驱逐类免训练方法质量风险大；DeepSeek-V4 这种训练时就压缩的方法离生产最近。
4. **位数**（量化）：看 K、V 是否分别处理、缩放因子的粒度、在真实 kernel 里是否真的更快还是只省显存。

判断标准：只报「KV 减少 X%」不够，要同时看相同显存下的吞吐、长上下文质量（RULER/MRCR，见 [10 篇第 8 节](10-positional-encoding-long-context.md)）和是否需要重新训练。

## 动手练习

**练习 1：FP8 的 MLA 缓存。** 用第 1/3 节的公式算 DeepSeek-V3 在 FP8 存 $c^{KV}$、BF16 存 RoPE 维时每 token 字节数（不计缩放因子）。**预期：** $(512\times1+64\times2)\times61=39{,}040$ 字节（精确值）。

<details markdown="1"><summary>参考解答</summary>

每层每 token：512 个 FP8 数 = 512 字节，64 个 BF16 数 = 128 字节，共 640 字节；× 61 层 = 39,040 字节，约 BF16 版本 70,272 的 56%。真实 kernel 还要存缩放因子（例如每 128 个数一个 FP32 缩放就多 16 字节），所以实际略大。

</details>

**练习 2：不解耦 RoPE 会怎样。** 在 `TinyMLA` 里把 RoPE 直接加到 $k^C$ 和 $q^C$ 上（不解耦），再比较吸收版和非吸收版。**预期：**（本机实测，种子 0） max|diff| ≈ 0.97（O(1) 量级即算对），而解耦版是 1.33e-15。

<details markdown="1"><summary>参考解答</summary>

见 [solutions/11_ex2.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/solutions/11_ex2.py)，真实输出：

```
不解耦 RoPE：吸收 vs 非吸收 max|diff| = 9.716e-01
参考：解耦 RoPE（原实现）max|diff| = 1.33e-15
```

非吸收版的分数是 $q^\top R(m)^\top R(n) W^{UK} c_n$。$R(n)$ 随 key 的位置 $n$ 变化，夹在 $W^{UK}$ 和 $c_n$ 之间，无法预先并进一个与 $n$ 无关的矩阵；吸收版缓存的是未旋转的 $c_n$，只能漏掉 $R(n)$，结果就错了。要吸收，只能在 decode 时对每个历史 token 重新展开 K——这正是 MLA 要省掉的计算。

</details>

**练习 3：索引器 key 改成 FP8。** 调用 `dsv4_pro_estimate(idx_bytes=1)`，把索引器 key 改成 FP8（1 字节），看估算变化。**预期：** CSA 每层每 token 从 $(576+64)/4=160$ 增到 $(576+128)/4=176$ 字节，总量 5,419.5 字节/token（原 4,940），返回 `(5419.5, 30, 31)`。

<details markdown="1"><summary>参考解答</summary>

$30\times176+31\times576/128=5280+139.5=5419.5$。增加约 10%：索引器 key 在 CSA 条目里占的比例不小，这也是 V4 把索引器 QK 路径做到 FP4 的动机之一。

延伸（DSA 退化为稠密）：在 `dsa_demo()` 里把 `topk` 改成 2048（= T），比较稀疏输出和**不带 top-k 掩码**的普通因果 MQA 注意力。**预期（本机实测）：** `dsa_demo(topk=2048)` 打印「稀疏 vs 掩码稠密 max|diff| = 3.11e-15」（1e-14 以内即算对），此时掩码就是普通因果掩码——k 不小于序列长度时 DSA 退化为稠密 MQA 注意力。

每个 query $t$ 的可选位置只有 $t+1$ 个，top-2048 一定把它们全选上（其余是被因果掩码屏蔽的 −inf，函数里用 `valid` 再屏蔽一次），所以 `allow` 等于因果掩码。用 `torch.softmax((q @ kv.T / 8).masked_fill(~causal, -inf), -1) @ kv` 作参考即可对照。

</details>

**练习 4：对照 V4 的约 2%。** 在交互计算器里把层数设为 32、头数 32、head_dim 128、GQA 组数 8，确认 GQA 行是 128 KiB/token。再把层数改回 61，用 CSA/HCA 行除以 GQA 行。**预期：** 4.82 KiB / 244 KiB ≈ 1.98%（±0.05 个百分点），与 V4 报告「约 2%」一致。

<details markdown="1"><summary>参考解答</summary>

32 层时 128 KiB（见 §2）；61 层时按比例为 249,856 字节 = 244 KiB；4,940 / 249,856 = 1.98%。脚本 `calculator()` 的最后一行打印同一个比值。

</details>

## 自检：你现在应该能

- 用 $L_\text{attn}\times2\times H_{kv}\times d_h\times b$ 算出 Llama-3.1-8B BF16 每 token 131,072 字节，并说出为什么这个公式不能直接套在 DeepSeek-V3 config 上（`num_key_value_heads`=128 是展开后的头数）；
- 算出 DeepSeek-V3 MLA BF16 每 token $61\times576\times2=70{,}272$ 字节，并说出 576 = `kv_lora_rank` 512 + `qk_rope_head_dim` 64；
- 写出 MLA 的 MQA 模式的 shape：query `[B, 128, 1, 576]`（decode 一步），KV 缓存 `[B, 1, T, 576]`，V 取前 512 维；
- 写出 DSA 索引器分数 $I_{t,s}$ 的公式，说出 top-k 之后核心注意力读多少条 KV、索引器仍要扫多少条；
- 解释为什么 RoPE 不解耦就做不了权重吸收。

## 延伸阅读

- [DeepSeek-V2 技术报告](https://arxiv.org/abs/2405.04434)（2.1 节 MLA、解耦 RoPE、权重吸收）
- [DeepSeek-V4 技术报告](https://arxiv.org/abs/2606.19348)（2.3 节 CSA/HCA，4.2.1 节配置）
- [DeepSeek-V4-Pro config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json) 与[参考推理代码](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/main/inference)
- [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245)
- [KIVI: Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750)
- [Kimi Linear](https://arxiv.org/abs/2510.26692)
- [Qwen4-35B-A3B 单卡 H100 部署分析](https://arxiv.org/abs/2612.17856)
- [DeepSeek-V3 config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json)
