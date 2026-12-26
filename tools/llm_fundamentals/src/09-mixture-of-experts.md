---
title: 混合专家（MoE）：路由、负载均衡与通信
desc: 每个 token 只用一小部分参数：路由器、共享专家、细粒度专家、无辅助损失均衡、专家并行的 all-to-all，以及推理时的含义
date: 2026/12/26
---

## 这一篇解决什么问题

2025–2026 年的前沿开源模型几乎都是混合专家（Mixture of Experts，MoE）模型：DeepSeek-V4-Pro 总参数 1.6T、每个 token 只激活 49B。这一篇讲清楚 MoE 层的计算图、路由器怎么选专家、为什么负载均衡是头号工程问题、专家并行（Expert Parallelism，EP）的通信成本，以及“总参数大、激活参数小”对训练和推理分别意味着什么。

**读完能做什么**：从模型 config 算出总参数和激活参数；读懂 DeepSeek/Qwen 报告里的路由和均衡设计；估算 EP 的 all-to-all 量；判断一个 MoE 部署是显存瓶颈还是通信瓶颈。

**预计用时：** 全篇约 5 小时（阅读 2.5 + 动手 2.5）；两周核心路线只读其中一部分，见 [00 篇路线图](00-overview.md)。前置：[GPT 结构](02-gpt-from-scratch.md) 里的 MLP（前馈网络）、[分布式训练](08-distributed-training.md) 的 all-to-all。

讲解顺序参考 Hugging Face 博客 [Mixture of Experts Explained](https://huggingface.co/blog/moe)（是什么 → 稀疏性 → 负载均衡 → 容量因子 → 并行与服务），生产细节以 DeepSeek-V3/V4 和 Qwen 的技术报告为准。

## 1. 从稠密 FFN 到 MoE

[第 02 篇](02-gpt-from-scratch.md) 里每个 transformer 层有一个 MLP（也叫前馈网络，Feed-Forward Network，FFN），对每个 token 独立计算：

$$\text{FFN}(u) = W_\text{down}\,\big(\text{SiLU}(W_\text{gate} u) \odot W_\text{up} u\big)$$

此处沿用 DeepSeek 等论文的列向量写法，W 为 [out,in]；换成本系列的行向量写法就是 $\text{FFN}(u)=\big(\text{SiLU}(uW_\text{gate})\odot uW_\text{up}\big)W_\text{down}$，$W_\text{gate}$: [D, ff]，和 [02 篇](02-gpt-from-scratch.md) 的代码一致。本篇模型宽度用系列符号 $D$（DeepSeek 报告里记作 $D$ 或 $h$）。

- $u$: [D]，一个 token 的隐藏向量；$W_\text{gate}, W_\text{up}$: [ff, D]；$W_\text{down}$: [D, ff]（列向量写法下的 shape）。$\odot$ 是逐元素相乘，SiLU（$x\cdot\text{sigmoid}(x)$）是逐元素的非线性函数；这种“门控投影 × 上投影”的结构叫 SwiGLU，共 3 个矩阵，参数量 $3\,D\,ff$。
- 「FFN 占三分之二参数」这个常见说法有前提：原始 GPT 式的 GELU MLP（2 个矩阵，ff = 4D），每层 FFN 参数 $2\times D\times4D=8D^2$，注意力 $4D^2$（Q、K、V、O 各 $D\times D$），FFN 占 $8/12=2/3$。现代 SwiGLU + GQA 模型比例更高：[02 篇](02-gpt-from-scratch.md) 按 Llama-3.1-8B 的 config 算出每层 MLP 1.76 亿参数、注意力 4200 万，MLP 占 block 参数的 **80%**。MoE 正是对这部分下手。

MoE 把这一个 FFN 换成 $E$ 个（专家数，Number of Experts；DeepSeek 报告里路由专家数记作 $N_r$）结构相同、参数不同的 FFN（叫“专家”，expert），外加一个小的**路由器**（router），对每个 token 只挑 $K$ 个专家计算，再按路由权重加权求和。参数量变成约 $E$ 倍，每个 token 的计算量只是 $K$ 个专家的。

<figure>
<svg viewBox="0 0 640 230" width="100%" xmlns="http://www.w3.org/2000/svg" font-size="11">
<rect x="10" y="95" width="70" height="40" rx="5" fill="#eceff1" stroke="#555"/><text x="45" y="112" text-anchor="middle">token u</text><text x="45" y="127" text-anchor="middle">[D]</text>
<rect x="110" y="95" width="80" height="40" rx="5" fill="#fff9c4" stroke="#555"/><text x="150" y="112" text-anchor="middle">路由器</text><text x="150" y="127" text-anchor="middle">s_i = σ(u·e_i) [N_r]</text>
<g>
<rect x="250" y="15" width="110" height="30" rx="4" fill="#c8e6c9" stroke="#555"/><text x="305" y="34" text-anchor="middle">共享专家（总是算）</text>
<rect x="250" y="60" width="110" height="24" rx="4" fill="#bbdefb" stroke="#1565c0" stroke-width="2"/><text x="305" y="76" text-anchor="middle">路由专家 3 ✓ g=0.6</text>
<rect x="250" y="90" width="110" height="24" rx="4" fill="#f5f5f5" stroke="#bbb"/><text x="305" y="106" text-anchor="middle" fill="#999">路由专家 …</text>
<rect x="250" y="120" width="110" height="24" rx="4" fill="#bbdefb" stroke="#1565c0" stroke-width="2"/><text x="305" y="136" text-anchor="middle">路由专家 41 ✓ g=0.4</text>
<rect x="250" y="150" width="110" height="24" rx="4" fill="#f5f5f5" stroke="#bbb"/><text x="305" y="166" text-anchor="middle" fill="#999">路由专家 …（不算）</text>
</g>
<path d="M80 115 L110 115 M190 115 L250 72 M190 115 L250 132 M80 105 Q160 20 250 30" stroke="#555" fill="none"/>
<rect x="420" y="95" width="100" height="40" rx="5" fill="#eceff1" stroke="#555"/><text x="470" y="112" text-anchor="middle">h = u + 共享 +</text><text x="470" y="127" text-anchor="middle">Σ g_i·FFN_i(u)</text>
<path d="M360 30 L420 105 M360 72 L420 112 M360 132 L420 120" stroke="#555" fill="none"/>
<text x="10" y="210">DeepSeek-V3：1 个共享 + 256 个路由专家，每 token 选 8 个；专家中间维 2048；671B 总参 / 37B 激活。</text>
</svg>
<figcaption>图 1：DeepSeekMoE 层。路由器给每个专家打分，取 top-K，被选中的专家才计算。</figcaption>
</figure>

## 2. 路由器：给专家打分、选 top-K、算权重

以 DeepSeek-V3（报告 §2.1.2，公式 12–15）为准。对第 $t$ 个 token 的 FFN 输入 $u_t$：

$$s_{i,t} = \text{Sigmoid}(u_t^\top e_i)$$

$$g'_{i,t} = \begin{cases} s_{i,t} & s_{i,t} \in \text{TopK}(\{s_{j,t}\}, K_r) \\ 0 & \text{否则} \end{cases}, \qquad g_{i,t} = \frac{g'_{i,t}}{\sum_j g'_{j,t}}$$

$$h_t = u_t + \sum_{i=1}^{N_s}\text{FFN}^{(s)}_i(u_t) + \sum_{i=1}^{N_r} g_{i,t}\,\text{FFN}^{(r)}_i(u_t)$$

- $e_i$: [D]，第 $i$ 个路由专家的“中心向量”，所有 $e_i$ 拼起来就是路由器的权重矩阵 [N_r, D]；
- $s_{i,t}$：token 与专家的亲和度，标量；
- $K_r$：每 token 激活的路由专家数（V3 为 8）；$N_s$：共享专家数（V3 为 1）；$N_r$：路由专家数（V3 为 256）；
- $g_{i,t}$：门控权重，只在选中的专家上非零，归一化后和为 1。

早期 MoE（Switch、GShard、Mixtral）用 softmax 打分。V3 改用 sigmoid，每个专家的分数独立，再在选中的 K 个里归一化。V4 又把打分函数从 sigmoid 换成 $\sqrt{\text{Softplus}(\cdot)}$（V4 报告 §2.1），其余流程（top-K、归一化、无辅助损失偏置）不变。路由器只有 $N_r \times D$ 个参数，计算可以忽略；它是可训练的，靠门控权重 $g$ 接收梯度。

## 3. 共享专家与细粒度专家（DeepSeekMoE）

[DeepSeekMoE（Dai et al. 2024）](https://arxiv.org/abs/2401.06066) 提出两点改动。DeepSeek-V3/V4 两点都用；Qwen3-30B-A3B 的 config 只有 128 个细粒度专家、没有共享专家；Qwen4-35B-A3B 据 arXiv 2612.17856 有 1 个共享专家：

- **细粒度专家切分**（fine-grained expert segmentation）：保持总参数不变，把每个专家的中间维 ff 切小、专家数变多，同时激活更多个。例如 16 个大专家选 2 个 → 64 个四分之一大小的专家选 8 个，计算量相同，但可选的组合从 $\binom{16}{2}=120$ 种变成 $\binom{64}{8}\approx 4.4\times10^9$ 种，每个专家可以更专门化。
- **共享专家隔离**（shared expert isolation）：留几个专家对每个 token 都算，承担通用知识，减少路由专家之间的冗余。

## 4. 总参数 vs 激活参数：真实模型

| 模型 | 总 / 激活参数 | 每层专家 | 每 token 激活 | 专家中间维 | 来源 |
|---|---|---|---|---|---|
| DeepSeek-V3 | 671B / 37B | 1 共享 + 256 路由 | 8 路由 + 1 共享 | 2048 | [V3 报告 §4.2](https://arxiv.org/abs/2412.19437) |
| DeepSeek-V4-Pro | 1.6T / 49B | 1 共享 + 384 路由 | 6 路由 + 1 共享 | 3072 | [V4 报告 §4.2.1](https://arxiv.org/abs/2606.19348) |
| DeepSeek-V4-Flash | 284B / 13B | 1 共享 + 256 路由 | 6 路由 + 1 共享 | 2048 | 同上 |
| Qwen3-30B-A3B | 约 30B / 约 3B | 128 | 8 | 768 | [config.json](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json) |
| Qwen4-35B-A3B | 35B / 3B（另有 20B n-gram 嵌入、2B MTP） | 256 | 8 路由 + 1 共享 | 512 | [arXiv 2612.17856](https://arxiv.org/abs/2612.17856) |

用 V3 验算一下 MoE 部分：每个专家 $3 \times 7168 \times 2048 \approx 44$M 参数；每层 257 个专家约 11.3B，58 个 MoE 层（61 层减去前 3 个稠密层）约 656B，接近总量 671B——MoE 专家占了 97% 以上的参数。每 token 激活 9 个专家 × 58 层 ≈ 23B，加上注意力、embedding 等稠密部分，得到 37B。

几点观察：

- 趋势是专家越来越多、越来越小（Qwen4 每个专家中间维只有 512），激活比例越来越低（V4-Pro 激活 3%）。
- V4 前 3 个 MoE 层改用 Hash 路由（按 token id 固定分配，而不是学出来的路由器）。
- Qwen3-30B-A3B 的 config 写着 `router_aux_loss_coef: 0.001`，用的是传统辅助损失；DeepSeek 用下面要讲的无辅助损失方法。

## 5. 负载均衡：MoE 训练的头号问题

如果路由器总是偏爱少数几个专家：

1. **路由坍塌**（routing collapse）：被选中的专家训练得更好 → 更容易被选中，其他专家几乎得不到训练，参数白放着；
2. **硬件效率**：EP 下每个专家在不同卡上，最忙的那张卡决定整层耗时，其他卡空等。

### 5.1 容量因子与丢 token

早期实现（Switch Transformer，[Fedus et al. 2021](https://arxiv.org/abs/2101.03961)）给每个专家固定的“容量”（一个 batch 最多处理几个 token），方便静态分配显存：

$$\text{capacity} = \frac{T \cdot K}{E} \times \text{capacity factor}$$

$T$ 是 batch 内 token 数。超出容量的 token 被丢弃（这一层不经过任何专家，只走残差）。容量因子越大丢得越少，但空位也要算、要占显存。DeepSeek-V3 报告明确说训练和推理**都不丢 token**——训练靠均衡做得足够好，推理靠专门的部署策略（§8 的冗余专家）。

### 5.2 辅助损失（auxiliary loss）

在训练损失里加一项，惩罚不均匀的路由（Switch 报告公式 4–6）：

$$\mathcal{L}_\text{aux} = \alpha \cdot E \sum_{i=1}^{E} f_i \cdot P_i$$

- $f_i$：这个 batch 里实际分给专家 $i$ 的 token 比例（来自 top-K 选择，不可导）；
- $P_i$：路由器给专家 $i$ 的平均概率（可导）；
- $E$：专家数（Switch 原文记作 $N$）；$\alpha$：系数（如 0.001）。分配完全均匀时 $\mathcal{L}_\text{aux}/\alpha = 1$。

问题：这项损失的梯度会和语言建模损失抢方向，$\alpha$ 大了伤模型质量，小了压不住不均衡。

### 5.3 DeepSeek-V3 的无辅助损失偏置

V3（报告 §2.1.2）给每个专家一个偏置 $b_i$，**只在选 top-K 时**加上：

$$g'_{i,t} = \begin{cases} s_{i,t} & s_{i,t} + b_i \in \text{TopK}(\{s_{j,t} + b_j\}, K_r) \\ 0 & \text{否则} \end{cases}$$

- 门控权重仍用原始 $s_{i,t}$，所以 $b_i$ 不改变输出的加权方式，只改变“谁被选中”；
- 每步结束时看整个 batch 的专家负载：过载的专家 $b_i$ 减 $\gamma$，欠载的加 $\gamma$。$\gamma$ 叫偏置更新速度，V4 报告给出 0.001；
- $b_i$ 不通过梯度更新，所以不干扰语言建模损失。

V3/V4 仍保留一个系数很小的**序列级**辅助损失（V4-Pro 为 0.0001），防止单条序列内极端不均衡。

### 5.4 动手：三种情况的负载直方图

[09_moe.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/09_moe.py) 实现 V3 风格的 MoE 层（sigmoid 打分、top-K、归一化门控、1 个共享专家），用 4 个簇、其中一簇占 70% 的有偏数据制造不均衡（16 个专家，top-2，每批 4096 token）。偏置更新的核心只有几行：

```python
def route(self, x, use_bias=True):
    s = torch.sigmoid(x @ self.centroid.T)            # s: [T, E]
    sel = s + self.bias if use_bias else s             # 偏置只用于选择
    idx = sel.topk(K, dim=-1).indices                  # idx: [T, K]
    g = s.gather(1, idx); g = g / g.sum(-1, keepdim=True)  # 门控来自原始 s: [T, K]
    return s, idx, g

# 每个训练步结束后
load = torch.bincount(idx.reshape(-1), minlength=E).float()  # [E]
mb.bias += gamma * torch.sign(load.mean() - load)            # 过载减，欠载加
```

真实输出（摘要；理想负载 = 4096×2/16 = 512）：

```
[正确性] 分组计算 vs 逐 token 循环 最大误差 = 2.38e-07

[均衡前]: max/理想 = 3.10, 最少 = 46, 变异系数 CV = 0.89
  专家 6  1586 ########################################
  专家13    46 #
  容量因子 1.0: 丢弃 35.5% 的 (token, 专家) 分配
  容量因子 1.25: 丢弃 27.2% 的 (token, 专家) 分配
  容量因子 2.0: 丢弃 9.5% 的 (token, 专家) 分配

[辅助损失 300 步后]: max/理想 = 1.09, 最少 = 446, 变异系数 CV = 0.05
  aux loss 最终 = 1.003（均匀分配时为 1.0）

[无辅助损失偏置 300 步后]: max/理想 = 1.20, 最少 = 436, 变异系数 CV = 0.10
  偏置范围 [-0.10, 0.19]，门控权重未被偏置改变
  容量因子 1.0: 丢弃 3.8%
  容量因子 1.25: 丢弃 0.0%
```

读这组数字：

- 不均衡时最忙的专家拿到理想值 3.1 倍的 token；即使容量因子 2.0 也要丢 9.5%。
- 这个实验里辅助损失是**唯一**的训练目标，所以它均衡得最好；真实训练中它要和语言建模损失权衡，这正是 V3 想避开的。
- 偏置方法不碰梯度，只改了 16 个标量，就把最大负载压到 1.2 倍，容量因子 1.25 时不再丢 token。

下面的动画用 8 个专家、top-2 演示同样的过程（红线是容量，红色部分是溢出）：

<div class="viz" id="viz-09-routing"></div>
<script src="/llm-fundamentals/assets/09-moe-routing.js"></script>

切到“无辅助损失偏置”，几批之后最热门的专家 E0 的偏置 b 变成负数，负载条逐渐拉平。

试一试：先停在“均衡前”，预测最热门专家是否超过红色容量线；切到“无辅助损失偏置”后预测 E0 的偏置符号（应为负），再看图核对。

## 6. 专家并行与 all-to-all

EP（[第 08 篇](08-distributed-training.md#8-ep) 提过）把专家分散到多卡。一个 MoE 层的执行分四步：

1. **分发（dispatch）**：每张卡按路由结果把 token 的隐藏向量发到对应专家所在卡（all-to-all）；
2. **Linear-1**：每个专家对收到的 token 做 gate/up 投影；
3. **Linear-2**：down 投影；
4. **合并（combine）**：结果发回 token 原来的卡（all-to-all），按 $g$ 加权求和。

**通信量**：每个 (token, 专家) 对，dispatch 发 $D$ 个元素，combine 回 $D$ 个元素。V4 报告的口径是 FP8 dispatch + BF16 combine 共 $3D$ 字节（报告里的 $h$ 即隐藏维），对应计算 $6\,D\,d_\text{ff}$ FLOPs。以 V3 为例，每 token 选 8 个专家，$D=7168$，每层每 token 约 $8 \times 3 \times 7168 \approx 172$ KB，58 层前向约 10 MB/token。

**拓扑约束**：V3 限制每个 token 最多发到 4 个节点（按每个节点上最高的几个专家分数之和挑节点），先走 IB 到目标节点同编号卡，再走 NVLink 分发。这样 IB 上的流量有上界，报告称每 token 平均可在每节点选 3.2 个专家而不增加 NVLink 开销。

**计算/通信重叠**：V4 报告给出完全隐藏通信的条件

$$\frac{C}{B} \le \frac{V_\text{comp}}{V_\text{comm}} = \frac{6\,D\,d_\text{ff}}{3D} = 2\,d_\text{ff}$$

- $C$：峰值算力（FLOP/s）；$B$：互联带宽（字节/秒）；
- V4-Pro 的 $d_\text{ff}=3072$，比值 6144 FLOPs/字节：每 1 GB/s 带宽能藏住约 6.1 TFLOP/s 计算。专家越小（$d_\text{ff}$ 越小），越难藏住通信——这是“细粒度专家”在系统侧的代价。

V4 的做法是把专家分成若干波次（wave），dispatch、两次线性层、combine 融合进一个流水化 kernel（开源为 DeepGEMM 中的 MegaMoE），报告称对非融合基线加速 1.50–1.73 倍，RL rollout 等小 batch 场景最高 1.96 倍。

## 7. MoE kernel：分组矩阵乘（grouped GEMM）

一张卡上通常放多个专家，每个专家收到的 token 数不同且每步都变。逐个专家调用矩阵乘会产生很多小 kernel；按 token 填充到相同长度又浪费算力。做法是：

1. 把 (token, 专家) 对按专家号排序，同一专家的 token 连续存放（permute）；
2. 一个 grouped GEMM kernel 一次处理所有专家，每组的行数不同；
3. 计算完再按原顺序放回（unpermute），乘门控权重累加。

脚本里用 Python 循环模拟这个过程，并和逐 token 计算对比（误差 2.38e-07）：

```python
flat_e = idx.reshape(-1)                           # [T*K] 每个分配的专家号
flat_t = torch.arange(T).repeat_interleave(K)      # [T*K] 对应 token 号
order = flat_e.argsort()                           # 按专家排序
counts = torch.bincount(flat_e, minlength=E)       # 每专家 token 数 [E]
xs = x[flat_t[order]]                              # dispatch 后输入 [T*K, D]
start = 0
for e in range(E):                                 # 真实系统里是一个 grouped GEMM
    n = counts[e].item()
    ys[start:start+n] = F.silu(xs[start:start+n] @ w1[e]) @ w2[e]
    start += n
y.index_add_(0, flat_t[order], ys * g.reshape(-1)[order, None])  # combine
```

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>用 DeepGEMM 的分组 GEMM 或 vLLM 的 fused MoE kernel，在 H100 上测 Qwen3-30B-A3B 一层 MoE 在 batch 1/64/1024 token 时的耗时，与逐专家调用 <code>torch.matmul</code> 对比。</div>

## 8. 推理时意味着什么

- **显存按总参数算，计算按激活参数算**。V4-Pro 每 token 只算 49B，但 1.6T 参数（专家用 FP4）都要放进显存，单机放不下，必须多机 EP。Qwen4-35B-A3B 这类小 MoE 则能放进一张 H100 NVL（94 GB）：据 arXiv 2612.17856，用 FP8 权重、把 20.5 GB 的 n-gram 表放主机内存时，GPU 上权重为 39.7 GB。
- **批大小小时是显存带宽瓶颈**（[第 05 篇](05-gpu-performance-model.md)）：decode 时每个专家只收到几个 token，矩阵乘退化成矩阵-向量乘，读权重的时间决定速度。batch 增大后，越来越多专家被激活，每个专家收到的 token 越多，算术强度才上来——MoE 要靠大 batch 才“变稠密”。
- **EP 用在服务中**：DeepSeek-V3 报告 §3.4 的部署：prefill 最小单元 4 节点 32 卡，注意力 TP4+SP 配 DP8，MoE 用 EP32；decode 最小单元 40 节点 320 卡，注意力 TP4+SP 配 DP80，MoE 用 EP320，每卡只放一个专家，其中 64 卡放冗余专家和共享专家。
- **冗余专家**：线上统计每个专家的负载，周期性（报告举例每 10 分钟）把热门专家复制多份。V3 prefill 阶段设 32 个冗余专家。
- **通信库**：[DeepEP](https://github.com/deepseek-ai/DeepEP) 提供 MoE dispatch/combine 的高吞吐与低延迟 all-to-all GPU kernel（含 FP8 dispatch）。vLLM、SGLang 的多机 MoE 部署都可接入。服务系统本身见 [第 07 篇](07-serving-systems.md)。

<div class="callout prod"><strong>生产中怎么做：</strong>
<ul>
<li>结构：细粒度专家（几百个）+ 1 个共享专家 + 逐专家独立打分（V3 用 sigmoid，V4 用 Sqrt(Softplus)）再取 top-K（DeepSeek-V3/V4；Qwen4 也是几百个细粒度专家 + 1 个共享专家，路由打分函数本文未核实）。</li>
<li>均衡：DeepSeek 用无辅助损失偏置 + 极小的序列级辅助损失，且不丢 token；Qwen3 公开 config 使用辅助损失系数 0.001。</li>
<li>训练：EP 是主并行维度，限制每 token 跨节点数；all-to-all 与计算靠调度（DualPipe）或融合 kernel（V4 MegaMoE）重叠。</li>
<li>稳定性：V4 报告把损失尖峰归因于 MoE 层的异常值，采用 Anticipatory Routing（用旧参数算路由）和 SwiGLU 截断（线性部分限制在 [−10, 10]）。</li>
<li>推理：prefill 与 decode 分开部署，decode 用很大的 EP；热门专家冗余复制；专家权重低精度（V4 路由专家为 FP4）。RL 训练中 rollout 的小 batch MoE 推理是另一个瓶颈，见 <a href="/llm-fundamentals/post-training-rl/">第 15 篇</a>。</li>
</ul></div>

## 读论文时怎么定位

MoE 论文通常改这几处之一：

- **路由函数**（softmax/sigmoid、top-K 还是阈值、Hash 路由、按 token 选专家还是按专家选 token）：看它是否破坏因果性（推理时不能看到未来 token）、是否让负载更难控制。
- **均衡方法**（辅助损失、偏置、容量）：看它在**多大范围**上统计负载——batch 级、序列级还是全局级，统计范围越小约束越强、对模型越伤。
- **专家粒度与数量**：越细越难做 kernel 和通信（见 §6 的 $C/B \le 2d_\text{ff}$）。论文只报质量不报吞吐时要警惕。
- **系统**（dispatch 实现、重叠、冗余专家）：看测试规模是否到多节点 EP，用的是 NVLink 全互联还是 IB。

判断离生产多远：是否在百亿激活、几百专家规模验证过；是否兼容 EP 和不丢 token；是否已在 DeepEP / vLLM / SGLang / Megatron-Core 中有实现。

## 动手练习

**练习 1：偏置步长。** 在 `09_moe.py` 中把 `gamma` 改为 0.001 和 0.1，各跑一次。**预期：**（本机实测，±0.05 内算对）：0.001 时 max/理想 = 1.11、CV 0.05；0.1 时 max/理想 = 2.44、CV 0.56；默认 0.01 为 1.20、CV 0.10。

<details markdown="1"><summary>参考解答</summary>

这个数据上负载差异只需要约 ±0.15 的偏置（默认运行打印的偏置范围 [-0.10, 0.19]）。步长 0.001 时 300 步最多移动 0.3，足够到位且振荡小；0.1 一步就超过所需范围，偏置在过载/欠载之间来回跳，负载反而更不均。V4 也设为 0.001（报告 §4.2.2），但真实训练的步数和批大小与这里不同，这个实验只说明步长要远小于偏置的有效范围。

</details>

**练习 2：细粒度专家。** 按 DeepSeekMoE 的细粒度切分改第 15 行：`E` 改为 64、`FF` 改为 32、`K` 改为 8（专家数 ×4、每个专家缩到 1/4、激活数 ×4，总参数和每 token 计算量都不变）。**预期：**（本机实测，±0.05）：均衡前 max/理想 = 5.77、CV 1.16；辅助损失后 1.18；偏置方法后 1.37（gamma=0.01）。

<details markdown="1"><summary>参考解答</summary>

理想负载变成 4096×8/64 = 512（不变），但每个专家只对应更窄的一块输入空间，有偏数据下最热门专家的相对负载更高（5.77 vs 3.10）。专家越多，每个专家的负载统计越噪，均衡越难；这也是 DeepSeek 在细粒度专家上需要专门均衡方法的原因。

</details>

**练习 3：验算 V4-Flash 专家参数。** 用表中数据验算 DeepSeek-V4-Flash：$D=4096$，专家中间维 2048，43 层，257 个专家/层，估算专家参数总量。**预期：**$3\times4096\times2048\times257\times43 \approx 278$B（277.8B），接近 284B 总量。

<details markdown="1"><summary>参考解答</summary>

每专家 $3\times4096\times2048=25{,}165{,}824$；× 257 = 6.468B/层；× 43 = 278.1B。这里假设所有 43 层都是 MoE 层（V4 前几层用 Hash 路由但仍是 MoE）；剩下约 6B 是注意力、嵌入和输出头。

</details>

**练习 4：能否隐藏 EP 通信。** 用 §6 的公式估算：H800 FP8 稠密峰值按 H100 SXM 数据表（3958 TFLOP/s 含稀疏，稠密减半）约 2 PFLOP/s，DeepSeek-V3（$d_\text{ff}=2048$）在 IB 50 GB/s 下能否完全隐藏 EP 通信？**预期：**$C/B \approx 4\times10^{4}$ FLOPs/字节 > $2d_\text{ff}=4096$，不能，差约 10 倍。

<details markdown="1"><summary>参考解答</summary>

$C/B = 1.979\times10^{15} / 5\times10^{10} \approx 39{,}580$ FLOPs/字节；$2d_\text{ff}=4096$；比值约 9.7。所以 V3 需要 DualPipe 把 all-to-all 与另一个微批的计算重叠，并限制每 token 最多 4 个节点来减少 IB 流量。

</details>

## 自检：你现在应该能

- 从 config 的 `hidden_size`、`moe_intermediate_size`、专家数、层数，算出 DeepSeek-V3 MoE 专家参数约 656B、每 token 激活专家参数约 23B；
- 说出 V3 的偏置 $b_i$ 只影响“选谁”，不影响门控权重，也不走梯度；
- 用容量公式 $T\cdot K/E\times$ 容量因子 算出 4096 token、top-2、16 专家、容量因子 1.25 时每个专家最多 640 个分配；
- 写出一个 (token, 专家) 对在 EP 中的通信字节（FP8 dispatch + BF16 combine = $3D$），并用 $C/B\le 2d_\text{ff}$ 判断能否隐藏通信；
- 解释为什么小批大小 decode 时 MoE 是显存带宽瓶颈。

## 延伸阅读

- Hugging Face, [Mixture of Experts Explained](https://huggingface.co/blog/moe)（本篇顺序的主要参考）
- Hugging Face, [Ultra-Scale Playbook — Expert Parallelism](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
- Fedus et al., [Switch Transformers](https://arxiv.org/abs/2101.03961)（容量因子、辅助损失）
- Dai et al., [DeepSeekMoE](https://arxiv.org/abs/2401.06066)（细粒度专家、共享专家）
- DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)（§2.1.2 无辅助损失均衡、§3.2.2 all-to-all、§3.4 部署）
- DeepSeek-AI, [DeepSeek-V4](https://arxiv.org/abs/2606.19348)（§3.1 EP 融合 kernel、§4.2 配置、§4.2.3 稳定性）
- [Qwen3-30B-A3B config](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json)；[Qwen4-35B-A3B 单卡 H100 部署分析](https://arxiv.org/abs/2612.17856)
- [DeepEP](https://github.com/deepseek-ai/DeepEP)
