---
title: 稀疏注意力：从 StreamingLLM、Quest 到 DSA、QSA、MoBA
desc: 每个 query 只读一小部分 KV：DeepSeek 的 DSA/CSA、Qwen 的 QSA 怎么用一个小"索引器"选 token，MoBA 为什么在论文评测里只用于 prefill；免训练的 Quest/H2O 为什么是背景；附可运行的 Quest vs MoBA 选页实验。
date: 2026/12/26
---

## 这一篇解决什么问题

上下文到 128K–1M 后，decode 每步要读整段 KV（[第 4 篇](04-inference-kv-cache.md)），prefill 注意力随长度平方增长。[第 11 篇](11-kv-compression.md)讲把 KV 存小；这一篇讲另一条路：**每个 query 只读一小部分 token 的 KV**，即稀疏注意力（sparse attention）。

2026 年的生产主线是**训练出来的稀疏注意力**（DSA、CSA、QSA）：便宜的索引器（indexer）给历史 token 或块打分 → top-k → 只在选中的 KV 上做正常注意力。Kimi 的 MoBA 是块级版本，论文评测里只在 prefill 用。免训练方法（StreamingLLM、H2O、Quest）是前史。

读完你能：

- 列出 DSA、CSA、QSA、MoBA、NSA 的打分对象、粒度、训练方式和**省 prefill 还是 decode**；
- 区分"写时决定"（丢 KV，省容量）和"读时决定"（每步挑，省带宽/计算）；
- 跑通 Quest vs MoBA 选页实验，读懂召回质量和输出误差两条曲线为什么不一致。

**预计用时：** 约 5 小时（阅读 2.5 + 动手 2.5），见 [00 篇路线图](00-overview.md)。前置：[第 2 篇](02-gpt-from-scratch.md)的注意力；"蒸馏""KL 散度"陌生先读 [机器学习从零开始](01a-ml-basics.md)。

## 先回到一个 query 在做什么

decode 时，query $q$（`[d_h]`，常见 128）和 $n$ 个历史 key 做内积、softmax，再加权求和 value：

$$
p_j = \frac{\exp(q \cdot k_j / \sqrt{d_h})}{\sum_{i=1}^{n} \exp(q \cdot k_i / \sqrt{d_h})}, \qquad o = \sum_{j=1}^{n} p_j \, v_j
$$

`K, V: [n, d_h]`。每层每个 KV 头要读 $2 n d_h$ 个数（见 [第 4 篇](04-inference-kv-cache.md)），$n$=1M 时这就是 decode 的瓶颈。

**稀疏注意力的想法**：大部分 $p_j$ 接近 0，只挑 $p_j$ 大的 $k$ 个 token（$k \ll n$）算，结果几乎一样。问题是：**不算出所有 $p_j$，怎么知道哪些大？** 下面每个方法都是一种回答。

<figure>
<svg viewBox="0 0 720 210" width="100%" xmlns="http://www.w3.org/2000/svg" font-size="13">
<rect x="10" y="20" width="160" height="50" fill="#eaf2fb" stroke="#2980b9"/><text x="90" y="42" text-anchor="middle">当前 query q</text><text x="90" y="60" text-anchor="middle" font-size="11">[d]</text>
<rect x="230" y="10" width="200" height="70" fill="#fdf2e9" stroke="#d35400"/><text x="330" y="35" text-anchor="middle">索引器：给 n 个 token/块打分</text><text x="330" y="55" text-anchor="middle" font-size="11">便宜：少头、低维、FP8/FP4、或按块</text><text x="330" y="70" text-anchor="middle" font-size="11">仍然是 O(n) 次打分</text>
<rect x="490" y="20" width="110" height="50" fill="#fdf2e9" stroke="#d35400"/><text x="545" y="50" text-anchor="middle">top-k</text>
<rect x="230" y="120" width="200" height="70" fill="#eafaf1" stroke="#27ae60"/><text x="330" y="145" text-anchor="middle">核心注意力：只读 k 个 KV</text><text x="330" y="165" text-anchor="middle" font-size="11">K_sel, V_sel: [k, d]，k ≪ n</text>
<rect x="490" y="130" width="110" height="50" fill="#eaf2fb" stroke="#2980b9"/><text x="545" y="160" text-anchor="middle">输出 o [d]</text>
<line x1="170" y1="45" x2="230" y2="45" stroke="#333" marker-end="url(#a12)"/><line x1="430" y1="45" x2="490" y2="45" stroke="#333" marker-end="url(#a12)"/>
<line x1="545" y1="70" x2="430" y2="140" stroke="#333" marker-end="url(#a12)"/><line x1="430" y1="155" x2="490" y2="155" stroke="#333" marker-end="url(#a12)"/>
<line x1="90" y1="70" x2="230" y2="150" stroke="#333" stroke-dasharray="4" marker-end="url(#a12)"/>
<defs><marker id="a12" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#333"/></marker></defs>
</svg>
<figcaption>"读时选择"的两段式：便宜的打分 → top-k → 只在选中的 KV 上做精确注意力。各方法差在打分器形状、粒度（token / 页 / 块）和来源（手写规则 / 训练）。</figcaption>
</figure>

## 注意力到底有多稀疏：证据和证据的边界

- **H2O**（NeurIPS 2023，[arXiv 2306.14048](https://arxiv.org/abs/2306.14048)）：OPT 在 Wiki-Text-103 上以"每行最大值的 1%"为阈值，注意力"超过 95% 稀疏"，少数"重击者"（heavy hitter）token 拿走大部分注意力。
- **Quest**（ICML 2024，[arXiv 2406.10774](https://arxiv.org/abs/2406.10774)）："除前两层外，只需不到 10% 的 token 就能达到相近精度"。
- **PSA**（2025，[arXiv 2503.00392](https://arxiv.org/abs/2503.00392)）：达到 95% 质量所需 token 数**随 query 和层变化很大**，固定 top-k 要么浪费、要么不够。

**边界**：都在公开数据集上测；据我查到的资料，没有公开论文在真实生产请求上测过（[阿里云百炼 ATC'25](https://www.usenix.org/system/files/atc25-wang-jiahao.pdf) trace 只公开 token 哈希，无法重放）。另外，**稀疏不等于选得准**：下面实验里打分方式不对时召回接近随机。

## 两个维度：什么时候决定、省的是哪个阶段

<figure>
<svg viewBox="0 0 380 420" width="100%" style="max-width:520px" xmlns="http://www.w3.org/2000/svg" font-size="12">
<rect x="5" y="5" width="370" height="160" fill="#fbeee6" stroke="#d35400"/>
<text x="190" y="27" text-anchor="middle" font-size="14">写时决定：丢掉的 KV 不再存</text>
<text x="15" y="52">· 例子：StreamingLLM（汇 + 窗口）、H2O、SnapKV</text>
<text x="15" y="74">· 省：KV 显存容量，也顺带省 decode 读取带宽</text>
<text x="15" y="96">· 风险：后来的问题需要被丢掉的 token → 找不回</text>
<text x="15" y="118">· prefill 仍算出每个 token 的 K、V，再选择存哪些</text>
<rect x="5" y="175" width="370" height="220" fill="#eaf2fb" stroke="#2980b9"/>
<text x="190" y="197" text-anchor="middle" font-size="14">读时决定：KV 全保留，每步挑</text>
<text x="15" y="222">· 不省 KV 容量（除非配合压缩/卸载到 CPU）</text>
<text x="15" y="244">· 每个 query 可选不同 token → 不会永久丢</text>
<text x="15" y="266">· 代价：每步跑一次索引器（O(n) 打分）</text>
<text x="15" y="292" font-weight="bold">prefill + decode 都稀疏（省计算和读带宽）：</text>
<text x="15" y="312">  DSA、CSA、QSA、NSA、Quest（Quest 只管 decode）</text>
<text x="15" y="338" font-weight="bold">只在 prefill 稀疏（省计算，不省 decode 带宽）：</text>
<text x="15" y="358">  MoBA（论文评测：生成阶段切回全注意力）、</text>
<text x="15" y="378">  MInference</text>
</svg>
<figcaption>写时决定 vs 读时决定，以及读时决定里"省哪个阶段"。</figcaption>
</figure>

## 生产主线：训练出来的索引器

生产模型的做法：**加一个小打分网络，训练它模仿完整注意力的分布**，再让主模型适应"只看 top-k"。

### DSA：DeepSeek-V3.2 的 lightning indexer

DeepSeek-V3.2 相对 V3.1-Terminus 唯一的结构改动是 DeepSeek 稀疏注意力（DSA）（[技术报告 arXiv 2512.02556](https://arxiv.org/abs/2512.02556)）。两个部件：

1. **闪电索引器（lightning indexer）**：对 query token $t$ 和每个之前的 token $s$ 打分：

$$
I_{t,s} = \sum_{j=1}^{H^I} w_{t,j} \cdot \mathrm{ReLU}\left(q^I_{t,j} \cdot k^I_s\right)
$$

   - $H^I$：索引器头数（很少）；$q^I_{t,j}$、$w_{t,j}$ 由 query token 算出；$k^I_s$ 所有索引器头共享；
   - 用 ReLU 而非 softmax（出于吞吐），可用 FP8。
2. **细粒度 token 选择**：按 $I_{t,:}$ 取 top-k token 做注意力，V3.2 每 query 选 **2048** 个。

复杂度：每个 query 仍和**所有** $n$ 个 token 打分（prefill $O(n^2)$、decode 每步 $O(n)$，常数很小）；核心注意力降到每 query $O(k)$。

**怎么训练**（报告 §2.1.1，从 128K 的 V3.1-Terminus 继续）：先**稠密预热**——只训索引器，用 KL 贴近"主注意力各头分数之和、L1 归一化"的分布（1000 步、2.1B token）；再**稀疏训练**——打开 top-k，全参数训 943.7B token，索引器输入 detach，主模型只用语言模型损失。DSA 建在 MLA（[第 11 篇](11-kv-compression.md)）的 MQA 模式上；报告说"在 kernel 层面，每个 KV 条目必须被多个 query 共享才高效"。

### CSA：DeepSeek-V4 先压缩、再稀疏

DeepSeek-V4（[arXiv 2606.19348](https://arxiv.org/abs/2606.19348)）的压缩稀疏注意力（CSA）先把每 $m$ 个 token 的 KV 压成一条（细节见 [第 11 篇](11-kv-compression.md)），再在 $n/m$ 条上做 DSA 式打分取 top-k，外加一小段滑动窗口原始 KV。V4-Flash：$m=4$、索引器 64 头 × 128 维、FP4、**top-k = 512**（V4-Pro 1024）。要点：**索引器打分条目少了 m 倍**。

### QSA：Qwen3.8-Flash-Next / Qwen4 的微块索引器

Qwen3.8-Flash-Next（[arXiv 2608.30320](https://arxiv.org/abs/2608.30320)；3/4 层 Gated DeltaNet，见 [第 13 篇](13-linear-attention-hybrid.md)）把 1/4 的全注意力层在继续预训练时换成 Qwen 稀疏注意力（QSA），因为 DSA 索引器的 $O(n^2)$ 在超长序列上不可忽略。索引器（报告式 12–16）：MQA 结构（$H$ 个 query 头、1 个共享 key 头）；key 按**不重叠微块**（每块 $r$ 个 token）平均池化，**先池化再加部分 RoPE**（用块起始位置）；各头 $\mathrm{ReLU}(q_{i,h} \cdot \bar k_b)$ 相加打分，只选已完整看过的块；预算 $K$ 选 $\lceil K/r \rceil$ 块，当前未满块总是包含。训练先蒸馏（token 分布块内取 **max** 池化再 KL，避免高分 token 被平均稀释）、再稀疏训练，在 256K 继续预训练阶段引入。结果（报告表 3）：RULER 512K–1M 区间 90.08 → 93.00；8 针 MRCR 512K 30.66 → 40.53、1M 20.71 → 26.44；短上下文 8 项平均 75.9 → 76.8。MTP（多 token 预测）在投机解码多步之间**复用 QSA 选出的索引**。Qwen4-35B-A3B（[arXiv 2612.17856](https://arxiv.org/abs/2612.17856)）沿用同一结构。

### MoBA：Kimi 的块均值门控（论文评测里只用于 prefill）

MoBA（[arXiv 2502.13189](https://arxiv.org/abs/2502.13189)）把上下文切成等长块，**用主注意力自己的 query** 和每块 key 均值做内积打分（式 6），取 top-k 块，无新增参数。块就是 top-k 门控里的"专家"（[第 9 篇](09-mixture-of-experts.md)）。因果性：不选未来块；**当前块强制选中**并做块内因果掩码。

论文 Llama-8B-1M-MoBA：1M 继续预训练后再用 MoBA 训 100B token，块 4096、top-k 12；最后 3 层保持完整注意力、其余 29 层用 MoBA（纯 MoBA 在 SFT 阶段有时欠佳）。论文称 MoBA 已用于支撑 Kimi 的长上下文请求。

**读这篇论文最容易漏的一句**（§3.3）："across all evaluation tasks, MoBA is used for prefill only, while we switch to full attention during generation for better performance"。所以：

- 质量表（RULER@128K 0.7818 vs 全注意力 0.7849、LongBench@32K 0.4828 vs 0.4821）测的是"MoBA prefill + 全注意力 decode"；
- 最高 6.5 倍加速是 1M token **prefill** 的注意力时间，不是端到端；
- decode 仍读全部 KV——它降的是长 prompt 的 TTFT，不解决 KV 显存或 decode 带宽问题。

和 QSA 比：MoBA 省掉独立索引器，但块大、均值会稀释孤立高分 token（见实验）。[第 14 篇](14-reading-papers.md)把这一节列为指标陷阱案例。

### NSA：DeepSeek 2025 年的三分支设计

NSA（Native Sparse Attention，ACL 2025，[arXiv 2502.11089](https://arxiv.org/abs/2502.11089)）早于 DSA：**压缩**、**选择**（用压缩分支分数选细粒度块）、**滑动窗口**三分支门控合并。27B 模型、260B token；64K 下前向 9.0 倍、反向 6.0 倍、解码最高 11.6 倍（A100、Triton，对比 FlashAttention-2）。同一 GQA 组共享选中块，与 DSA 同一 kernel 约束。

### 五个方案放在一起

| | 打分对象 | 打分器 | 怎么得到 | 每步读多少 | 稀疏用在 |
|---|---|---|---|---|---|
| DSA（V3.2） | 每个 token | 独立索引器，ReLU，FP8 | 稠密蒸馏 + 稀疏训练 | top-2048 token | prefill + decode |
| CSA（V4） | 每 m=4 token 压成的条目 | 同 DSA，FP4 | 预训练 | top-512（Flash）/ 1024（Pro）条目 + 滑窗 | prefill + decode |
| QSA（Qwen3.8-Flash-Next/4） | 微块（r token 平均池化） | 独立 MQA 索引器，ReLU | max 池化蒸馏 + 稀疏训练 | 预算 K token | prefill + decode |
| NSA | 压缩块 → 细粒度块 | 压缩分支的注意力分数 | 预训练 | 选中块 + 滑窗 + 压缩块 | prefill + decode |
| MoBA（Kimi） | 块（4096 token 均值） | 主 query · 块均值，无新参数 | 继续训练 | top-12 块（含当前块） | **论文评测中只用于 prefill**；decode 全注意力 |

## 背景：免训练方法

- **StreamingLLM**（ICLR 2024，[arXiv 2309.17453](https://arxiv.org/abs/2309.17453)）：只留最近窗口会崩，**再保留开头 4 个 token**（注意力汇，attention sink）即可恢复。论文称可稳定建模 400 万 token，但窗口外内容全部丢失。
- **H2O**：按累计注意力保留"重击者" + 最近 token，其余**永久驱逐**；未来 query 可能需要被驱逐的 token。**SnapKV**（[arXiv 2404.14469](https://arxiv.org/abs/2404.14469)）类似，用提示词末尾"观察窗口"决定保留哪些 KV。
- **Quest**（ICML 2024）：读时决定、按页选、只管 decode。每页（对齐 PagedAttention，[第 7 篇](07-serving-systems.md)）写入时记下 key 的**逐通道最小值 $m_i$、最大值 $M_i$**，读时算上界分

$$
U = \sum_{i=1}^{d_h} \max(Q_i m_i,\; Q_i M_i)
$$

  $U$ 是页内任意 token 与 $Q$ 内积的**上界**——页里只要有一个高分 token，页分就高。passkey 检索（10K、100K）里，Quest 在各小预算下准确率 65%–100%，同预算的 H2O、TOVA、StreamingLLM 都不超过 10%（prefill 时就丢了要找的 token）。每步读取约为全量的 $1/S + K/\text{页数}$（$S$ 页大小，$K$ 选中页数）；页 16、64K 上下文时约降 8 倍。
- **MInference**（[arXiv 2407.02490](https://arxiv.org/abs/2407.02490)）：只加速 **prefill**，离线给每个头定稀疏模式。**ShadowKV**（[arXiv 2410.21465](https://arxiv.org/abs/2410.21465)）/ **RetrievalAttention**（[arXiv 2409.10516](https://arxiv.org/abs/2409.10516)）：KV 卸载到 CPU，每步搬回选中的少量 KV。

**为什么生产走向训练**：手写规则会漏；模型没见过"只看 top-k"，误差逐层累积。训练索引器 + 稀疏继续训练同时解决两者，代价是一次继续预训练（DSA 约 945B token）。

## 动手：Quest vs MoBA 选页，在埋了"针"的玩具注意力上

完整代码：[12_sparse_attention.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/12_sparse_attention.py)（图写到 `./out/`）。$n=8192$、$d_h=128$、页大小 16（512 页）；同页 key = 共享"主题向量" + 噪声，4 个离群通道，第 0 个 token 是注意力汇；埋 8 根针，两种模式：**针=单个 token**（针页只有 1 个 token 与 query 对齐）、**针=整页**（16 个都中度对齐）。

```python
def quest_scores(q, K):
    Kp = K.view(n_pages, P, d)                        # [n_pages, P, d]
    kmin, kmax = Kp.min(1).values, Kp.max(1).values   # [n_pages, d]，写入时就能算好
    return torch.maximum(q * kmin, q * kmax).sum(-1)  # [n_pages] 每页内积上界

def moba_scores(q, K):
    kmean = K.view(n_pages, P, d).mean(1)             # [n_pages, d] 块均值
    return kmean @ q                                  # [n_pages]

def sparse_attention(q, K, V, keep_tokens):
    s = K[keep_tokens] @ q / math.sqrt(d)             # 只在选中 token 上算
    return torch.softmax(s, 0) @ V[keep_tokens]       # 重新归一化后的输出 [d]
```

最后一页（"当前块"）总被选中，其余按分数取 top-k 页。指标：选中 token 的真实注意力质量（mass）、输出相对误差 $\lVert o_{\text{sparse}} - o \rVert / \lVert o \rVert$（err）、针所在页命中率（hit）。64 个 query 平均，本机 CPU 约 5 秒。真实输出（节选预算行）：

```text
[mode=token] N=8192, d=128, page=16; query 0: sink 质量=0.038, 针所在页质量=0.887, 覆盖 95% 质量需要 466 个 token（5.69%）
 budget | Oracle / Quest / MoBA
     32 | mass=0.170 err=2.676 hit=0.12 | mass=0.135 err=2.762 hit=0.12 | mass=0.013 err=1.384 hit=0.01
     64 | mass=0.434 err=1.184 hit=0.38 | mass=0.385 err=1.329 hit=0.38 | mass=0.022 err=1.413 hit=0.02
    128 | mass=0.824 err=0.323 hit=0.88 | mass=0.804 err=0.377 hit=0.86 | mass=0.040 err=1.521 hit=0.03
    256 | mass=0.941 err=0.063 hit=1.00 | mass=0.940 err=0.063 hit=1.00 | mass=0.093 err=1.670 hit=0.08
   2048 | mass=0.974 err=0.027 hit=1.00 | mass=0.974 err=0.027 hit=1.00 | mass=0.491 err=1.040 hit=0.47

[mode=block] N=8192, d=128, page=16; query 0: sink 质量=0.105, 针所在页质量=0.688, 覆盖 95% 质量需要 2675 个 token（32.65%）
 budget | Oracle / Quest / MoBA
     32 | mass=0.108 err=6.889 hit=0.01 | mass=0.105 err=5.940 hit=0.03 | mass=0.100 err=2.165 hit=0.12
     64 | mass=0.302 err=2.131 hit=0.25 | mass=0.291 err=2.104 hit=0.27 | mass=0.286 err=1.292 hit=0.38
    128 | mass=0.655 err=0.562 hit=0.75 | mass=0.646 err=0.608 hit=0.76 | mass=0.632 err=0.921 hit=0.88
    256 | mass=0.837 err=0.197 hit=1.00 | mass=0.836 err=0.197 hit=1.00 | mass=0.740 err=0.823 hit=1.00
   2048 | mass=0.929 err=0.077 hit=1.00 | mass=0.928 err=0.078 hit=1.00 | mass=0.883 err=0.419 hit=1.00
```

<figure><img src="/llm-fundamentals/assets/12-sparse-budget.png" alt="召回质量与输出误差随预算变化" style="max-width:100%"><figcaption>上排：针是单个 token；下排：针是整页。左：召回的注意力质量；右：输出相对误差（对数轴）。黑=按真实页质量选（Oracle），蓝=Quest，橙=MoBA 块均值。</figcaption></figure>

怎么读：

1. **单 token 针时，块均值几乎失明**。预算 256 token（3.1%）时 Quest 召回 94.0%、误差 0.063，同 Oracle；MoBA 只召回 9.3%、命中 8% 的针——对齐 token 被 15 个噪声平均掉了。
2. **整页针时，块均值可用**：预算 128 时 MoBA 命中 88% 的针（Quest 76%），但召回质量和误差仍不如 Quest（漏掉了拿约 10% 质量的汇所在第 0 页）。
3. **召回质量和输出误差不是同一个指标**。预算很小时，Oracle 召回最多的质量，误差却可能比 MoBA 还大：单 token 模式预算 32 时 Oracle err 2.676、MoBA 1.384；整页模式预算 32、64 时 Oracle 6.889/2.131、MoBA 2.165/1.292。原因：只选中一两根针时，重新归一化把全部权重压到这几个 value 上，离真实输出（几百个 token 的加权平均）更远；MoBA 什么都没抓到，输出接近平均，误差反而小。反转**只在极小预算出现**：单 token 模式预算 64 时已是 Oracle 1.184 < MoBA 1.413。
4. **结论依赖数据假设**。玩具 key 没训练过（训练过的 MoBA 会让 key 在块内"可平均"）；Quest 追平 Oracle 部分因为同页共享主题向量让包围盒很窄。[第 14 篇](14-reading-papers.md)换成 key 彼此独立随机后，20 个种子平均 Quest 命中 5.65/8、块均值 5.20/8，差距小得多。

## 交互图：每种方法选中了哪些页

拖动预算、切换"针=单个 token / 整页"，看三种打分选了哪些页（粗框）。数据按同样规则生成（64 页 × 16 token，d=32，4 根针）。

试一试："针=单个 token"、预算 8 页，先预测命中数（预期 Quest 4/4、MoBA 1/4）；再切到"整页"（预期都是 4/4）。

<div class="viz" id="sparse-select"></div>
<script src="/llm-fundamentals/assets/12-sparse-select.js"></script>

## 稀疏注意力的核心 tradeoff

- **索引器仍是 O(n)**：DSA 靠低精度和少头压常数，CSA 先压 m 倍，QSA 降到 $n/r$，MoBA 用大块（练习 4 算这一项）。
- **召回漏掉**：对策是保留部分稠密——Quest 前两层不稀疏，MoBA 最后 3 层及 decode 全注意力，V4-Flash 前两层纯滑窗。
- **粒度 vs kernel**：token 级准但读取分散；块/页级连续，但无关 token 占预算。

<div class="callout prod"><strong>生产中怎么做：</strong>2026 年开源前沿模型的长上下文层基本是"训练过的索引器 + top-k"，prefill 和 decode 都稀疏（DSA、CSA、QSA）。KV 全部保留，容量靠 MLA/压缩/FP8；索引器先蒸馏再稀疏训练；kernel 让多头共享选中的 KV。MoBA 公开评测是"prefill 用 MoBA、生成切回全注意力"，收益在 TTFT；Kimi Linear 走 KDA + MLA 的另一条路（第 13 篇）。</div>

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>用 vLLM 加载 DeepSeek-V3.2 或 Qwen4-35B-A3B，测 decode 延迟随上下文（32K→256K）的变化并对比完整注意力模型；用 Nsight 看索引器与稀疏注意力 kernel 的耗时占比。DeepSeek 的推理参考实现见 <a href="https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/tree/main/inference">DeepSeek-V3.2-Exp/inference</a>。</div>

## 读论文时怎么定位

1. **写时还是读时？** 省容量（可能永久丢）还是省带宽/计算？
2. **稀疏用在 prefill、decode 还是两者？** 找原文"生成阶段用什么注意力"。
3. **打分器多贵？** 打分 $n$、$n/m$ 还是 $n/r$ 条，什么精度？粒度和框架页大小（vLLM 常见 16）对得上吗？
4. **要训练吗？** 继续训练多少 token；免训练类是否只在 Llama + LongBench 上测。
5. **指标与基线**：召回、输出误差、下游任务还是实测延迟？对比 FlashAttention/FlashInfer 了吗？能否与分页 KV、前缀缓存、投机解码共存？

新的免训练稀疏论文要进生产，得先回答"为什么不用已训练好稀疏注意力的 DeepSeek/Qwen 模型"。

## 动手练习

在临时目录里运行（图写到 `./out/`）。

**练习 1：改页大小。** `python 12_sparse_attention.py --page 64`，记录预算 1024 时单 token 模式三列。**预期：**（同种子 ±0.001）Oracle mass 0.951、Quest 0.951、MoBA 0.171；对比 P=16 同预算 0.961 / 0.960 / 0.337。

<details markdown="1"><summary>参考解答</summary>

实测（`--page 64`，单 token 模式）：

```text
 512 | mass=0.826 err=0.313 hit=0.88 | mass=0.794 err=0.400 hit=0.85 | mass=0.095 err=1.752 hit=0.08
1024 | mass=0.951 err=0.051 hit=1.00 | mass=0.951 err=0.052 hit=1.00 | mass=0.171 err=1.710 hit=0.15
```

页变大 4 倍，同预算只能选 1/4 的页。Quest 仍接近 Oracle，但要 1024 token 才达到 ~95%（每根针连带读 63 个无关 token）。MoBA 更差（0.337 → 0.171）。整页模式下 MoBA 变化小（1024 时 0.931，Oracle 0.959）。结论：页越大，块级打分越依赖"相关内容成片出现"。
</details>

**练习 2：加 max 池化打分。** `python 12_sparse_attention.py --maxdot`，比较 MaxDot 列（每页取 $\max_j q\cdot k_j$，要读全部 key，仅作理想上限）与 Oracle。**预期：**单 token 模式各预算 MaxDot 与 Oracle 的 mass 相差 ≤ 0.001；整页模式 ≤ 0.006。

<details markdown="1"><summary>参考解答</summary>

单 token 模式 MaxDot 与 Oracle 在 32–128 完全相同（0.170/0.434/0.824），256 以上差 0.001；整页模式最大差在预算 64（0.296 vs 0.302）。块打分的损失主要来自"平均"，用 max 代替 mean 就几乎追平 Oracle——QSA 蒸馏用块内 max 池化也是这个道理。
</details>

**练习 3：固定 k vs 按质量自适应。** `python 12_sparse_attention.py --adaptive`，看覆盖 90% 质量所需页数。**预期：**单 token 模式 min=8、中位=9、max=9 页；整页模式 min=61、中位=76、max=85 页。

<details markdown="1"><summary>参考解答</summary>

两种分布所需页数差约 8 倍。固定 top-k 按前者设 9 页，后者召回不足；按后者设 85 页，前者浪费约 9 倍带宽。这就是 PSA 说的固定 top-k 两难，真实模型还要乘上层、头的差异。
</details>

**练习 4：算索引器开销。** DSA 索引器每 token 每层一个 128 维 FP8 key（128 字节）；核心注意力每个选中 token 读一个 576 维 BF16 潜在向量（1152 字节），top-2048。估算每层每个 decode token 的读取字节。**预期：**$n$=128K 时索引器 16.0 MiB、核心 2.25 MiB（7.1 倍）；$n$=1M 时索引器 128.0 MiB、核心 2.25 MiB（56.9 倍）。

<details markdown="1"><summary>参考解答</summary>

```python
for n in [131072, 1048576]:
 idx = n * 128 * 1            # 每 token 一个 128 维 FP8 key
 core = 2048 * 576 * 2        # top-2048 × 576 维 × BF16
 print(n, idx / 2**20, core / 2**20, idx / core)
# 131072 16.0 2.25 7.11
# 1048576 128.0 2.25 56.89
```

$n$=1M 时索引器读取是核心注意力的约 57 倍，瓶颈变成"读索引 key"。CSA 4 倍压缩 + FP4（再降约 8 倍）、QSA 微块（再降 $r$ 倍）都在压这一项。（未计入索引器 query 侧计算和 top-k 开销。）
</details>

## 自检：你现在应该能

- 写出 Quest 上界打分公式，说明为什么它对"页里只有一个高分 token"有效而块均值不行；
- 说出 DSA、CSA、QSA、MoBA 的打分对象、是否训练、稀疏用在哪个阶段；
- 解释为什么 MoBA 评测数字不能论证"decode 带宽下降"；
- 用实验数字说明"召回高"不等于"误差小"，并指出反转出现在哪些预算；
- 给定 $n$、索引 key 维度与精度、top-k，估算 decode 一步索引器和核心注意力各读多少字节。

## 延伸阅读

- DeepSeek-V3.2 技术报告（DSA）：[arXiv 2512.02556](https://arxiv.org/abs/2512.02556)
- DeepSeek-V4 技术报告（CSA/HCA）：[arXiv 2606.19348](https://arxiv.org/abs/2606.19348)
- Qwen3.8-Flash-Next 架构报告（QSA）：[arXiv 2608.30320](https://arxiv.org/abs/2608.30320)
- Qwen4-35B-A3B 单卡 H100 部署分析：[arXiv 2612.17856](https://arxiv.org/abs/2612.17856)
- MoBA：[arXiv 2502.13189](https://arxiv.org/abs/2502.13189)（§3.3 评测设置），代码 [MoonshotAI/MoBA](https://github.com/MoonshotAI/MoBA)
- NSA：[arXiv 2502.11089](https://arxiv.org/abs/2502.11089)
- Quest：[arXiv 2406.10774](https://arxiv.org/abs/2406.10774)
- StreamingLLM：[arXiv 2309.17453](https://arxiv.org/abs/2309.17453)；H2O：[arXiv 2306.14048](https://arxiv.org/abs/2306.14048)；SnapKV：[arXiv 2404.14469](https://arxiv.org/abs/2404.14469)
- MInference：[arXiv 2407.02490](https://arxiv.org/abs/2407.02490)；ShadowKV：[arXiv 2410.21465](https://arxiv.org/abs/2410.21465)；RetrievalAttention：[arXiv 2409.10516](https://arxiv.org/abs/2409.10516)
- PSA（稀疏度随 query/层变化）：[arXiv 2503.00392](https://arxiv.org/abs/2503.00392)
- 阿里云百炼生产 trace（USENIX ATC'25）：[论文](https://www.usenix.org/system/files/atc25-wang-jiahao.pdf)，[数据](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon)
- Lilian Weng，[The Transformer Family Version 2.0](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/)（稀疏注意力模式综述）

下一篇：[线性注意力与混合架构](13-linear-attention-hybrid.md)——Qwen 那 3/4 的 GDN 层是什么。
