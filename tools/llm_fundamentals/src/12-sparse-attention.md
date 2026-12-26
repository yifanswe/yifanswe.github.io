---
title: 稀疏注意力：从 StreamingLLM、Quest 到 DSA、QSA、MoBA
desc: 每个 query 只读一小部分 KV：DeepSeek 的 DSA/CSA、Qwen 的 QSA、Kimi 的 MoBA 怎么用一个小"索引器"选 token；免训练的 Quest/H2O 为什么是背景；附可运行的 Quest vs MoBA 选页实验。
date: 2026/12/26
---

## 这一篇解决什么问题

上下文到 128K–1M token 之后，decode 每生成一个 token 都要把整段 KV 缓存读一遍（[第 4 篇](04-inference-kv-cache.md)），prefill 的注意力计算随长度平方增长。[第 11 篇](11-kv-compression.md)讲的是"把每个 token 的 KV 存得更小"；这一篇讲另一条路：**每个 query 只去读一小部分 token 的 KV**，也就是稀疏注意力（sparse attention）。

2026 年的生产主线是**训练出来的稀疏注意力**：DeepSeek-V3.2 的 DSA、DeepSeek-V4 的 CSA、Qwen3.8-Flash-Next / Qwen4 的 QSA、Kimi 的 MoBA。它们共同的结构是"一个便宜的打分器（索引器，indexer）先给所有历史 token 或块打分 → 取 top-k → 只在选中的 KV 上做正常注意力"。免训练的方法（StreamingLLM、H2O、Quest 等）是这条路线的前史，也是你读论文时最常遇到的一类"给现成模型加补丁"的工作。

读完你能：

- 说清"注意力是稀疏的"这句话有哪些证据，证据的边界在哪；
- 画出 DSA、CSA、QSA、MoBA、NSA 各自的打分对象、选择粒度和训练方式；
- 区分"写时决定"（丢弃 KV，永久）和"读时决定"（KV 都在，每步挑），并知道它们各省的是显存还是带宽；
- 跑通一个 Quest 选页 vs MoBA 块均值选页的实验，看懂"召回的注意力质量 vs 预算"曲线；
- 拿到一篇新的稀疏注意力论文，30 分钟内判断它离生产多远。

预计用时：阅读 3 小时，动手 3 小时（含练习）。

前置：注意力的公式和形状见 [第 2 篇](02-gpt-from-scratch.md)；"训练""损失""蒸馏"这些词如果陌生，先读 [机器学习从零开始](01a-ml-basics.md)。

本篇的讲解顺序参考了 Lilian Weng 的 [The Transformer Family Version 2.0](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/) 中"稀疏注意力模式"一节：先固定模式（窗口、全局 token），再基于内容的选择。不同的是这里把 2025–2026 年生产模型放在前面讲，因为那是你在工作中真正要维护的东西。

## 先回到一个 query 在做什么

decode 时，当前 token 的 query 向量 $q$（形状 `[d]`，d 是每个注意力头的维度，常见 128）要和历史上 $n$ 个 token 的 key 逐个做内积，再 softmax 成概率，再按概率加权求和 value：

$$
p_j = \frac{\exp(q \cdot k_j / \sqrt{d})}{\sum_{i=1}^{n} \exp(q \cdot k_i / \sqrt{d})}, \qquad o = \sum_{j=1}^{n} p_j \, v_j
$$

- $k_j, v_j$：第 $j$ 个历史 token 的 key、value，形状都是 `[d]`，整体 `K, V: [n, d]`；
- $p_j$：注意力概率，$n$ 个加起来等于 1；
- $o$：输出，形状 `[d]`。

成本：要从显存读出全部 `K, V`（$2nd$ 个数 × 层数 × KV 头数）。$n$=1M 时这就是 decode 的瓶颈。

**稀疏注意力的想法**：如果大部分 $p_j$ 接近 0，那只挑出 $p_j$ 大的那 $k$ 个 token（$k \ll n$），只在它们上面算 softmax 和加权和，结果几乎一样。问题只有一个：**不算出所有 $p_j$，怎么知道哪些大？** 整篇文章的每个方法，都是对这个问题的一种回答。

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
<figcaption>所有"读时选择"的稀疏注意力都是这个两段式：便宜的打分 → top-k → 只在选中的 KV 上做精确注意力。各方法的差别在打分器的形状、打分的粒度（token / 页 / 块）和它是怎么得到的（手写规则 / 训练）。</figcaption>
</figure>

## 注意力到底有多稀疏：证据和证据的边界

几篇论文直接测过：

- **H2O**（NeurIPS 2023）：在 Wiki-Text-103 验证集上用预训练 OPT 做推理，以"每行最大值的 1%"为阈值统计，报告注意力矩阵"超过 95% 稀疏"，并发现累计注意力分数呈幂律分布，少数"重击者"（heavy hitter）token 拿走了大部分注意力（[arXiv 2306.14048](https://arxiv.org/abs/2306.14048)）。
- **Quest**（ICML 2024）：逐层统计，"除前两层外，只需不到 10% 的 token 就能达到相近精度"，所以 Quest 和它比较的基线都不在前两层用稀疏（[arXiv 2406.10774](https://arxiv.org/abs/2406.10774)）。
- **PSA**（2025）：在 LongBench 的 QMSum 和 GovReport 上发现，要累计到某个注意力质量（例如 95%）所需的 token 数**随 query 和层变化很大**，所以固定的 top-k 要么浪费、要么不够（[arXiv 2503.00392](https://arxiv.org/abs/2503.00392)）。

**边界**：这些都是在公开数据集上测的。据我查到的资料，没有公开论文在**真实生产请求**上测过注意力稀疏度——生产 trace 论文（如阿里云百炼的 USENIX ATC'25 论文 [KVCache Cache in the Wild](https://www.usenix.org/system/files/atc25-wang-jiahao.pdf)）出于隐私只公开了 token 的哈希值（`tokens_hashes_input`），可以分析前缀复用，但没有原文就没法重放模型、测注意力分布。所以"生产流量里注意力有多稀疏"目前只能靠各家内部数据，读论文时看到"X% sparsity"要问一句：在什么数据、哪一层、哪种阈值下测的。

还有一个容易漏的点：**稀疏度和"选得准"是两回事**。就算 95% 的质量集中在 5% 的 token，你也得在不读全部 KV 的情况下找到这 5%。下面的实验会看到，打分方式不对时，召回的质量可能比随便选还差。

## 两个维度：在什么时候决定、决定后能不能反悔

<figure>
<svg viewBox="0 0 720 230" width="100%" xmlns="http://www.w3.org/2000/svg" font-size="12">
<rect x="10" y="10" width="340" height="210" fill="#fbeee6" stroke="#d35400"/>
<text x="180" y="32" text-anchor="middle" font-size="14">写时决定：丢掉的 KV 不再存</text>
<text x="20" y="58">· 例子：StreamingLLM（汇 + 窗口）、H2O、SnapKV</text>
<text x="20" y="80">· 省的是：显存容量（KV 总量变小）</text>
<text x="20" y="102">· 也省带宽：读的少了</text>
<text x="20" y="124">· 风险：后来的问题需要被丢掉的 token → 永久找不回</text>
<text x="20" y="146">· prefill 仍然对每个 token 算出了 K、V</text>
<text x="20" y="168">  （写时选择发生在"算完之后、存之前"）</text>
<rect x="370" y="10" width="340" height="210" fill="#eaf2fb" stroke="#2980b9"/>
<text x="540" y="32" text-anchor="middle" font-size="14">读时决定：KV 全保留，每步挑</text>
<text x="380" y="58">· 例子：Quest、DSA、CSA、QSA、MoBA、NSA</text>
<text x="380" y="80">· 省的是：每步读的带宽和注意力计算</text>
<text x="380" y="102">· 不省 KV 总量（除非配合压缩/卸载到 CPU）</text>
<text x="380" y="124">· 每个 query 可以选不同的 token → 不会永久丢</text>
<text x="380" y="146">· 代价：每步都要跑一次索引器（O(n) 打分）</text>
<text x="380" y="168">· ShadowKV / RetrievalAttention：KV 放 CPU，</text>
<text x="380" y="190">  只把选中的搬回 GPU，兼顾容量</text>
</svg>
<figcaption>写时决定 vs 读时决定。生产主线（DSA、CSA、QSA、MoBA）全部是读时决定，KV 容量交给第 11 篇讲的压缩（MLA、CSA 的 m 倍压缩、FP8 存储）去解决。</figcaption>
</figure>

## 生产主线：训练出来的索引器

免训练方法用手写规则估计"哪些 token 重要"（下一节讲）。生产模型的做法是：**加一个小的打分网络，训练它去模仿完整注意力的分布**，然后让主模型适应"只看 top-k"。下面按时间顺序讲，后一个都是在前一个的问题上改的。

### DSA：DeepSeek-V3.2 的 lightning indexer

DeepSeek-V3.2 相对 V3.1-Terminus 唯一的结构改动就是加了 DeepSeek 稀疏注意力（DeepSeek Sparse Attention，DSA）（[技术报告 arXiv 2512.02556](https://arxiv.org/abs/2512.02556)）。两个部件：

1. **闪电索引器（lightning indexer）**：对 query token $t$ 和每个之前的 token $s$ 算一个分数：

$$
I_{t,s} = \sum_{j=1}^{H^I} w_{t,j} \cdot \mathrm{ReLU}\left(q^I_{t,j} \cdot k^I_s\right)
$$

   - $H^I$：索引器的头数（很少）；$q^I_{t,j}$ 和权重 $w_{t,j}$ 由 query token 算出；$k^I_s$ 由历史 token 算出，所有索引器头共享一个 key；
   - 用 ReLU 而不是 softmax，报告说是出于吞吐考虑；索引器可以用 FP8 实现。
2. **细粒度 token 选择**：按 $I_{t,:}$ 取 top-k 个 token，只在这些 token 的 KV 上做注意力。V3.2 每个 query 选 **2048** 个 KV token。

注意索引器的复杂度：每个 query 仍要和**所有** $n$ 个 token 打分，即每个 query $O(n)$；prefill 时 $n$ 个 query 各做一次，总体是 $n \times O(n) = O(n^2)$（decode 每生成一个 token 是 $O(n)$），只是常数很小（头少、维度低、FP8）。核心注意力降到 $O(nk)$。

**怎么训练**（报告第 2.1.1 节，从 128K 上下文的 V3.1-Terminus 继续训练）：

- **稠密预热**：保持完整注意力，冻结其他参数，只训练索引器。目标分布是"主注意力把所有头的分数加起来、再在序列维 L1 归一化"，用 KL 散度（衡量两个概率分布差多少的损失）让索引器输出去贴近它。1000 步、共 2.1B token。
- **稀疏训练**：打开 top-k 选择，所有参数一起训练 943.7B token；索引器继续只在选中集合上对齐主注意力，并且索引器的输入从计算图上断开（detach），主模型只由语言模型损失训练。

DSA 实例化在 MLA（[第 11 篇](11-kv-compression.md)）的 MQA 模式上：每个潜在向量被同一个 query token 的所有头共享，这样一次选中的 KV 能被多个头复用——报告明确说"在 kernel 层面，每个 KV 条目必须被多个 query 共享才高效"。

### CSA：DeepSeek-V4 先压缩、再稀疏

DeepSeek-V4（[arXiv 2606.19348](https://arxiv.org/abs/2606.19348)）的压缩稀疏注意力（Compressed Sparse Attention，CSA）把 DSA 叠在 KV 压缩上：

1. 每 $m$ 个 token 的 KV 压成一条（$n$ 条变成 $n/m$ 条）；
2. 索引器的 key 也做同样的压缩，然后对这 $n/m$ 条压缩 KV 用 DSA 的方式打分、取 top-k；
3. 选中的压缩 KV 再拼上一小段滑动窗口内的原始 KV（补局部细节），做共享 KV 的 MQA。

V4-Flash 的参数：$m=4$，索引器 64 个 query 头、头维 128，**top-k = 512**；与 CSA 交错的 HCA 层压缩率 $m'=128$ 且不做稀疏选择；前两层是纯滑动窗口。报告还说索引器内的注意力用 FP4 计算，并且 V4 选了比 V3.2 更小的 top-k。整体效果：1M 上下文下 V4-Pro 单 token FLOPs 是 V3.2 的 27%、KV 缓存是 10%。压缩本身在 [第 11 篇](11-kv-compression.md) 讲，这里只要记住：**压缩让索引器要打分的条目少了 m 倍**，直接降低了 DSA 那个 $O(n)$ 的打分成本。

### QSA：Qwen3.8-Flash-Next / Qwen4 的微块索引器

Qwen3.8-Flash-Next 架构报告（[arXiv 2608.30320](https://arxiv.org/abs/2608.30320)）里，每 4 层有 3 层是 Gated DeltaNet（[第 13 篇](13-linear-attention-hybrid.md)），1 层是全注意力；继续预训练时这些全注意力层换成 Qwen 稀疏注意力（Qwen Sparse Attention，QSA）。报告直接点出动机：DSA 的索引器是 $O(n^2)$，序列越长开销越不可忽略。

QSA 的索引器（报告式 12–16）：

- MQA 结构：$H$ 个索引器 query 头，1 个共享 key 头；query 过 RMSNorm；
- key 按**不重叠的微块**（每块 $r$ 个 token）做平均池化，再 RMSNorm，得到每块一个压缩 key；**先池化、再加位置编码**（部分 RoPE，128 维里 64 维加旋转），每块用起始位置——这样不会把不同旋转相位的向量平均在一起；
- 打分：对每个 query $i$ 和块 $b$，把各头的 $\mathrm{ReLU}(q_{i,h} \cdot \bar k_b)$ 加起来；**块因果**：只有整块都已经看过（块末位置 $\le i$）的块才能被打分；
- 给定 token 预算 $K$，选 $\lceil K/r \rceil$ 个最高分的块，展开成 token 再截断到 $K$；当前未满的那个块总是包含。

训练也是两阶段：先把主干的完整注意力分布蒸馏给索引器（对 token 级分布在块内取 **max** 池化再归一化，避免平均把单个高分 token 稀释掉，然后用 KL 散度），再做稀疏训练；在 256K 序列长度的继续预训练阶段引入。

结果（报告表 3）：RULER 在 512K–1M 区间 90.08 → 93.00；8 针 MRCR 在 512K 从 30.66 到 40.53、1M 从 20.71 到 26.44；短上下文 8 项基准平均 75.9 → 76.8。稀疏版在超长区间反而**更好**，一个合理解释是去掉了大量无关 token 的"噪声质量"，但报告本身没有给因果证明。报告还提到 MTP（多 token 预测）模块在投机解码的多步之间**复用 QSA 选出的索引**。

Qwen4-35B-A3B（[部署分析 arXiv 2612.17856](https://arxiv.org/abs/2612.17856)）沿用这一结构：四分之三层是 GDN，四分之一是 QSA，"每 token 的 KV 缓存很小"。

### MoBA：Kimi 的块均值门控

MoBA（Mixture of Block Attention，[arXiv 2502.13189](https://arxiv.org/abs/2502.13189)）把上下文切成等长块，**直接用主注意力自己的 query** 和每块 key 的均值做内积打分（论文式 6），取 top-k 块。思路借自混合专家（[第 9 篇](09-mixture-of-experts.md)）的 top-k 门控：块就是"专家"。

因果性的两条规则：不能选未来的块；**当前块（query 所在块）强制选中**并在块内做因果掩码——因为当前块的均值包含了 query 之后的 token。

部署配置：论文说 MoBA 已用于支撑 Kimi 的长上下文请求。1M 继续训练时块大小 4096、top-k 12；为保住部分完整注意力能力，**最后 3 层保持完整注意力**、其余 29 层换成 MoBA（论文称 SFT 阶段纯 MoBA 有时效果欠佳）。

和 QSA 比：MoBA 没有单独的索引器，打分直接用主 query 与块均值，省一个模块但块很大（4096）；QSA 用独立的小索引器、更细的微块、max 池化蒸馏。

### NSA：DeepSeek 2025 年的三分支设计

NSA（Native Sparse Attention，ACL 2025，[arXiv 2502.11089](https://arxiv.org/abs/2502.11089)）早于 DSA，是"原生可训练"路线的代表。它把 KV 按时间块组织，走三条分支：**压缩**（粗粒度块表示）、**选择**（用压缩分支的注意力分数给块打分、选细粒度块）、**滑动窗口**（局部），三路输出用一个由输入经 MLP + sigmoid 得到的门控加权合并。论文在 27B 模型、260B token 上预训练，报告 64K 长度下前向 9.0 倍、反向 6.0 倍、解码最高 11.6 倍加速（A100、Triton 实现，对比 FlashAttention-2）。NSA 强调 kernel 设计：一组 query（GQA 同组的头）共享同一批选中块，连续加载进 SRAM——这和 DSA"KV 必须被多 query 共享"是同一个约束。

### 四个生产方案放在一起

| | 打分对象 | 粒度 | 打分器 | 怎么得到 | 每步读多少 |
|---|---|---|---|---|---|
| DSA（V3.2） | 每个 token | token | 独立索引器，ReLU，FP8 | 稠密蒸馏 + 稀疏训练 | top-2048 token |
| CSA（V4） | 每 m=4 token 压成的条目 | 压缩条目 | 同 DSA，FP4 | 预训练 | top-512（Flash）/ 1024（Pro）条目 + 滑窗 |
| QSA（Qwen3.8-Flash-Next/4） | 微块（r 个 token 平均池化） | 微块 → token | 独立 MQA 索引器，ReLU | max 池化蒸馏 + 稀疏训练 | 预算 K token |
| MoBA（Kimi） | 块（4096 token 均值） | 块 | 主 query · 块均值 | 继续训练 | top-12 块（含当前块） |

## 背景：免训练方法，以及你会读到的"补丁"类论文

这些方法不改模型权重，直接套在现成模型上。它们解释了为什么生产方案最后都要训练一个索引器。

- **StreamingLLM**（ICLR 2024，[arXiv 2309.17453](https://arxiv.org/abs/2309.17453)）：只保留最近一个窗口的 KV 时，一旦文本超过窗口，模型就崩了；但**再保留开头 4 个 token**（"注意力汇"，attention sink）就能恢复。原因是模型训练出了"把多余注意力倒给开头几个 token"的习惯，这些 token 未必有语义。论文称可稳定建模 400 万 token，相对"滑窗 + 重算"最高 22.2 倍加速。代价：窗口外的内容全部丢失，不能做长距离检索。这个"汇"现象后来被许多设计吸收（DeepSeek-V4、NSA 的滑动窗口分支保证局部；Kimi Linear 报告提到 KDA 的输出门可缓解注意力汇）。
- **H2O**：按累计注意力分数保留"重击者" + 最近 token，其余**永久驱逐**。问题：重要性是对过去的 query 算的，未来的 query 可能需要被驱逐的 token。
- **SnapKV**（[arXiv 2404.14469](https://arxiv.org/abs/2404.14469)）：用提示词末尾一个"观察窗口"里的 query 看每个头关注哪些位置，prefill 后就压缩 KV。也是写时决定。
- **Quest**（ICML 2024）：读时决定、按页选。每页（与 PagedAttention 的页对齐，[第 7 篇](07-serving-systems.md)）写入时记下 key 的**逐通道最小值 $m_i$ 和最大值 $M_i$**；读时对 query $Q$ 算每页的上界分

$$
U = \sum_{i=1}^{d} \max(Q_i m_i,\; Q_i M_i)
$$

  每个通道上 $Q_i k_i$ 的最大可能值就是这两个乘积中较大的一个，所以 $U$ 是这一页里任意 token 与 $Q$ 内积的**上界**——页里只要有一个高分 token，页分就高。Quest 的 KV 全部保留，所以不会永久丢信息。论文的 passkey 检索测试（10K 和 100K 两组长度）里，Quest 在各个小预算下的准确率为 65%–100%，同预算的 H2O、TOVA、StreamingLLM 都不超过 10%——这些写时驱逐的方法在 prefill 时就把后来要找的那个 token 丢掉了。Quest 每步读的数据量约为全量 KV 的 $1/S + K/\text{页数}$（$S$ 是页大小，读 min/max 的部分；$K$ 是选中页数），论文举例：页大小 16、64K 上下文，读取量约降 8 倍。
- **MInference**（[arXiv 2407.02490](https://arxiv.org/abs/2407.02490)）：只加速 **prefill**。离线为每个头确定一种稀疏模式（A 形、竖线-斜线、块稀疏），推理时按模式动态建索引并用定制 kernel 计算。论文给的动机数字：8B 模型在单张 A100 上 prefill 1M token 要 30 分钟。
- **ShadowKV**（[arXiv 2410.21465](https://arxiv.org/abs/2410.21465)）/ **RetrievalAttention**（[arXiv 2409.10516](https://arxiv.org/abs/2409.10516)）：把 KV（或 value）卸载到 CPU，GPU 上只留低秩 key 或近邻检索索引，每步把选中的少量 KV 搬回来。RetrievalAttention 指出普通近邻检索索引效果差，因为 query 和 key 的分布不同（OOD），需要专门的检索算法。

**为什么生产最后都走向训练**：免训练方法的打分规则（累计分、上界、块均值）和模型真正的注意力不一致时就会漏；而且模型训练时从没见过"只看 top-k"，推理时突然稀疏，误差会逐层累积。训练索引器 + 稀疏继续训练同时解决这两件事：打分器被直接优化去对齐真实注意力，主模型也适应了稀疏输入。代价是要一次继续预训练（DSA 约 945B token）。

## 动手：Quest vs MoBA 选页，在埋了"针"的玩具注意力上

完整代码：[12_sparse_attention.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/12_sparse_attention.py)。设置：$n=8192$、$d=128$、页大小 16（512 页）；同页 token 的 key 共享一个"主题向量"加噪声（页内 key 彼此相关、块很紧凑，这个假设对块打分有利，下面会说它的影响），4 个通道有固定大偏移（模拟真实 key 的离群通道），第 0 个 token 是注意力汇；埋 8 根针，两种模式：

- **针=单个 token**：针所在页只有 1 个 token 与 query 对齐，其余 15 个是噪声；
- **针=整页**：针所在页 16 个 token 都与 query 中度对齐（一整段相关内容）。

两种打分的核心代码：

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

每个预算下最后一页（"当前块"）总被选中，剩余预算按分数取 top-k 页。指标：选中 token 的真实注意力质量之和、输出相对误差 $\lVert o_{\text{sparse}} - o \rVert / \lVert o \rVert$、针所在页的命中率。64 个 query 平均，本机 CPU 约 6 秒。真实输出（节选）：

```text
[mode=token] query 0: sink 质量=0.038, 针所在页质量=0.887, 覆盖 95% 质量需要 466 个 token（5.69%）
 budget | Oracle / Quest / MoBA
    128 | mass=0.824 err=0.323 hit=0.88 | mass=0.804 err=0.377 hit=0.86 | mass=0.040 err=1.521 hit=0.03
    256 | mass=0.941 err=0.063 hit=1.00 | mass=0.940 err=0.063 hit=1.00 | mass=0.093 err=1.670 hit=0.08
   2048 | mass=0.974 err=0.027 hit=1.00 | mass=0.974 err=0.027 hit=1.00 | mass=0.491 err=1.040 hit=0.47

[mode=block] query 0: sink 质量=0.105, 针所在页质量=0.688, 覆盖 95% 质量需要 2675 个 token（32.65%）
    128 | mass=0.655 err=0.562 hit=0.75 | mass=0.646 err=0.608 hit=0.76 | mass=0.632 err=0.921 hit=0.88
    256 | mass=0.837 err=0.197 hit=1.00 | mass=0.836 err=0.197 hit=1.00 | mass=0.740 err=0.823 hit=1.00
   2048 | mass=0.929 err=0.077 hit=1.00 | mass=0.928 err=0.078 hit=1.00 | mass=0.883 err=0.419 hit=1.00
```

<figure><img src="/llm-fundamentals/assets/12-sparse-budget.png" alt="召回质量与输出误差随预算变化" style="max-width:100%"><figcaption>上排：针是单个 token；下排：针是整页。左：召回的注意力质量；右：输出相对误差（对数轴）。黑=按真实页质量选（理论最优），蓝=Quest，橙=MoBA 块均值。</figcaption></figure>

怎么读这些数：

1. **单 token 针时，块均值几乎失明**。预算 256 token（3.1%）时 Quest 召回 94.0% 质量、误差 0.063，和最优一样；MoBA 只召回 9.3%，命中 8% 的针。原因：一个对齐 token 被 15 个噪声 token 平均掉，块均值分数和普通页差不多。Quest 的上界只要页里有一个高分 token 就会高。
2. **整页针时，块均值可用**：预算 128 时 MoBA 命中 88% 的针，比 Quest 的 76% 还高，但召回质量和误差仍不如 Quest（它漏掉了注意力汇所在的第 0 页，汇单独拿了约 10% 质量）。
3. **这不是说 MoBA 不行**。MoBA 在生产里是**训练过的**：模型会学会让 key 在块内"可平均"，玩具数据里的 key 没有经过这种训练。这恰好说明了 QSA 为什么在蒸馏时用 **max 池化**、为什么 NSA/CSA 保留滑动窗口和细粒度分支：平均池化天然会稀释孤立的高分 token。
5. **结论依赖数据假设**。这里 Quest 几乎追平最优，部分原因是"同页共享主题向量"让页内 key 很紧凑，min/max 包围盒很窄、上界很紧。[第 14 篇](14-reading-papers.md)换了一个对 Quest 不利的设置（key 彼此独立随机、针是"随机 key + 0.6q"），20 个种子平均下 Quest 命中 5.65/8 根针、块均值 5.20/8，差距小得多。读稀疏注意力论文时同样要问：它的 key 分布假设和真实模型一致吗？
4. 小预算下"最优"的误差反而比 MoBA 大（128 token 以下）：只选中一部分针时，重新归一化会把权重集中到少数几个 value 上，输出偏离更远。**质量召回率和输出误差不是同一个指标**，论文只报其中一个时要留意。

## 交互图：每种方法选中了哪些页

拖动预算，切换"针=单个 token / 整页"，看三种打分各选了哪些页（粗框），以及召回的质量。数据是浏览器里用同样规则生成的小例子（64 页 × 16 token，d=32，4 根针）。

<div class="viz" id="sparse-select"></div>
<script src="/llm-fundamentals/assets/12-sparse-select.js"></script>

## 稀疏注意力的核心 tradeoff

- **索引器本身仍是 O(n)**。每个 query 要给所有 token/块打分（每个 query $O(n)$，整段序列累计 $O(n^2)$，与上文 DSA 一节说的 $O(n^2)$ 是同一件事）。DSA 靠低精度和少头压常数；CSA 先压 m 倍；QSA 用微块池化把打分条目降到 $n/r$；MoBA 用大块。1M 上下文时这一项不能忽略，QSA 报告就是为此设计的。
- **召回漏掉**：top-k 选错就永远看不到那个 token（在这一步）。PSA 指出固定 k 对不同 query/层不合适；Quest 不在前两层用稀疏；MoBA 保留最后 3 层完整注意力；V4-Flash 前两层用纯滑窗。
- **粒度**：token 级（DSA）选得最准，但 KV 读取是散的；块/页级（Quest、MoBA、QSA 展开后）读取连续、kernel 友好，但块内有不相关 token 占预算。
- **kernel 友好度**：GPU 一次读一整块连续内存最划算；同组 query 选同一批 KV 才能复用。NSA 和 DSA 报告都把这一条写成设计约束。
- **要不要训练**：免训练方法能当天套上现成模型；训练过的方法质量更好，但需要一次继续预训练（DSA 约 945B token）。

<div class="callout prod"><strong>生产中怎么做：</strong>2026 年开源前沿模型的长上下文层基本都是"训练过的索引器 + top-k"：DeepSeek-V3.2 用 DSA（top-2048 token，FP8 索引器），DeepSeek-V4 用 CSA（4 倍压缩后 DSA，top-k 在 V4-Flash 为 512、V4-Pro 为 1024，FP4 索引器，与 128 倍压缩的 HCA 交错；V4-Flash 前两层纯滑窗，V4-Pro 前两层用 HCA），Qwen3.8-Flash-Next 与 Qwen4-35B-A3B 在 1/4 的层用 QSA（其余 3/4 是 Gated DeltaNet），Kimi 的 MoBA 论文称其已用于支撑 Kimi 的长上下文请求（块 4096、top-12、最后 3 层完整注意力；注意 Kimi Linear 走的是 KDA + MLA 的另一条路，见第 13 篇）。共同点：KV 仍全部保留（容量靠 MLA/压缩/FP8 解决），每步只读选中的部分；索引器都先用完整注意力蒸馏、再稀疏继续训练；kernel 设计让同一 token 的多个头共享选中的 KV。推理框架方面，Qwen4 部署分析论文在单卡 H100 上对比了 vLLM、SGLang、TokenSpeed 和 llama.cpp，均已 day-0 支持该模型。</div>

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>用 vLLM 加载 DeepSeek-V3.2 或 Qwen4-35B-A3B，测 decode 延迟随上下文长度（32K→256K）的变化，与同规模完整注意力模型对比；用 Nsight 看索引器 kernel 和稀疏注意力 kernel 各占多少时间。DeepSeek 的推理参考实现见 <a href="https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/tree/main/inference">DeepSeek-V3.2-Exp/inference</a>。</div>

## 读论文时怎么定位

拿到一篇稀疏注意力论文，按这几个问题拆：

1. **写时还是读时？** 丢 KV（省容量，可能永久丢信息）还是每步选（省带宽，KV 仍要存）？
2. **打分器是什么、多贵？** 规则（上界、均值、累计分）还是训练出来的？每个 query 打分的条目数是 $n$、$n/m$ 还是 $n/r$？用什么精度？
3. **粒度**：token、页、块？和推理框架的页大小（vLLM 常见 16）对不对得上？
4. **要训练吗？** 免训练的一般是"补丁"类论文，评估多在 LLaMA 系模型 + LongBench/RULER；训练类要看继续训练了多少 token。
5. **只加速 prefill 还是 decode？** MInference 只管 prefill；Quest、DSA 主要省 decode 读取。
6. **报的指标**：召回质量、输出误差、下游任务、实测延迟——哪个？实测是在什么框架、什么 GPU 上？有没有和 FlashAttention / FlashInfer 的完整注意力比？
7. **离生产多远**：能否和 PagedAttention、前缀缓存、连续批处理、投机解码共存？（QSA 专门处理了 MTP 复用索引；免训练方法很少讨论这些。）

一个经验判断：2026 年再出一篇"免训练、在 Llama-3-8B 上把 LongBench 保持在 99%"的论文，它要进生产，就得回答"为什么不用已经训练好稀疏注意力的 DeepSeek/Qwen 模型"。

## 动手练习

1. **改页大小**：把 `P` 从 16 改成 64，重跑。预期：Quest 在"单 token 针"模式下召回质量下降（上界更松，噪声页的上界也变高），MoBA 更差；"整页针"模式变化较小。记录 256 token 预算时的数字。
2. **加 max 池化打分**：仿照 QSA 蒸馏时的思路，写一个 `maxdot_scores`：每页取 `max_j (q · k_j)`（这需要读全部 key，只作为"理想块打分"的上限参考）。预期：结果和 Oracle 几乎重合，说明块打分损失主要来自"平均"这一步。
3. **固定 k vs 按质量自适应**：对每个 query，求覆盖 90% 质量所需的最少页数，打印 64 个 query 的分布（最小、中位、最大）。预期：两种模式下分布宽度很不一样，这就是 PSA 说的"固定 top-k 的两难"。
4. **算索引器开销**：假设 DSA 索引器 64 头 × 128 维、FP8，主注意力 128 头 × 576 维（MLA 潜在维）、BF16、top-2048。写个小函数，在 $n$ = 128K 和 1M 时估算每个 decode token 索引器读字节数 vs 核心注意力读字节数。预期：$n$=1M 时索引器读取的 key 字节数远超核心注意力，这就是 CSA 先压缩、QSA 用微块的原因。

## 延伸阅读

- DeepSeek-V3.2 技术报告（DSA）：[arXiv 2512.02556](https://arxiv.org/abs/2512.02556)
- DeepSeek-V4 技术报告（CSA/HCA）：[arXiv 2606.19348](https://arxiv.org/abs/2606.19348)
- Qwen3.8-Flash-Next 架构报告（QSA）：[arXiv 2608.30320](https://arxiv.org/abs/2608.30320)
- Qwen4-35B-A3B 单卡 H100 部署分析：[arXiv 2612.17856](https://arxiv.org/abs/2612.17856)
- MoBA：[arXiv 2502.13189](https://arxiv.org/abs/2502.13189)，代码 [MoonshotAI/MoBA](https://github.com/MoonshotAI/MoBA)
- NSA：[arXiv 2502.11089](https://arxiv.org/abs/2502.11089)
- Quest：[arXiv 2406.10774](https://arxiv.org/abs/2406.10774)
- StreamingLLM：[arXiv 2309.17453](https://arxiv.org/abs/2309.17453)
- H2O：[arXiv 2306.14048](https://arxiv.org/abs/2306.14048)
- SnapKV：[arXiv 2404.14469](https://arxiv.org/abs/2404.14469)；MInference：[arXiv 2407.02490](https://arxiv.org/abs/2407.02490)；ShadowKV：[arXiv 2410.21465](https://arxiv.org/abs/2410.21465)；RetrievalAttention：[arXiv 2409.10516](https://arxiv.org/abs/2409.10516)
- PSA（稀疏度随 query/层变化）：[arXiv 2503.00392](https://arxiv.org/abs/2503.00392)
- 阿里云百炼生产 trace（USENIX ATC'25）：[论文](https://www.usenix.org/system/files/atc25-wang-jiahao.pdf)，[数据](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon)
- Lilian Weng，[The Transformer Family Version 2.0](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/)（稀疏注意力模式的综述）

下一篇：[线性注意力与混合架构](13-linear-attention-hybrid.md)——Qwen 那 3/4 的 GDN 层是什么。
