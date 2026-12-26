---
title: 后训练与强化学习：SFT、GRPO 与 rollout 基础设施
desc: 从预训练底座到可部署助手：SFT 的模板与损失掩码、DPO、GRPO 与可验证奖励；重点讲一次 RL 步骤在集群上怎么跑——rollout、奖励、训练、权重同步，共置与分离、长尾与异步、训练/推理数值不一致。
date: 2026/12/26
---

## 这一篇解决什么问题

预训练（[03 篇](03-training.md)）得到的底座模型（base model）只会续写文本。DeepSeek-R1、Qwen3、Kimi K2 这类能对话、能长链推理的模型，是在底座上再做几轮**后训练（post-training）**得到的：先用监督微调（Supervised Fine-Tuning，SFT）教会格式和基本行为，再用强化学习（Reinforcement Learning，RL）在可自动判分的任务上把能力推上去。

RL 是 infra 工程师目前要面对的最复杂的训练负载：一个训练步骤里同时有一个推理引擎（vLLM/SGLang）在大批量生成、一组 CPU/沙箱在判分、一个训练引擎（FSDP/Megatron）在反向传播，最后还要把几百 GB 的新权重推回推理引擎。读完这一篇你能：

- 写出 SFT 的数据格式和损失掩码，说清为什么只对回答 token 算损失；
- 写出 DPO 和 GRPO 的损失，逐项说出每个符号是什么张量、从哪个系统组件来；
- 画出一次 RL 步骤的时间线，说清共置（colocated）和分离（disaggregated）部署、同步和异步的 GPU 利用率差别；
- 解释训练端和推理端对同一权重算出的 logprob 为什么不一样，以及截断重要性采样（Truncated Importance Sampling，TIS）怎么修；
- 读 verl/slime/OpenRLHF/NeMo-RL 的文档和新 RL 论文时，知道它改的是算法层还是系统层。

**预计用时：** 全篇约 12 小时（阅读 9 + 动手 3；阅读含 4 小时原文：DeepSeekMath §4.1、DeepSeek-R1 §2 与附录 B.1、DAPO §3、GSPO §4–5）；两周核心路线只读其中一部分，见 [00 篇路线图](00-overview.md)。

GSPO 即组序列策略优化（Group Sequence Policy Optimization，Qwen 团队 2025，[arXiv 2507.18071](https://arxiv.org/abs/2507.18071)）：在 GRPO 基础上把重要性比值从"逐 token"改成"整条回答、按长度归一化"，§7 细讲。

配套代码：[15_grpo.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/15_grpo.py)（Mac CPU 约 20 秒）、[15_reinforce_toy.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/15_reinforce_toy.py)（策略梯度、KL、重要性采样的数值例子，1 秒）。

## 1. 后训练流水线：生产中的几个阶段

<figure>
<svg viewBox="0 0 680 170" width="100%" xmlns="http://www.w3.org/2000/svg" font-size="12">
<defs><marker id="a15" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<rect x="5" y="50" width="110" height="50" fill="#eceff1" stroke="#90a4ae"/><text x="60" y="72" text-anchor="middle">底座模型</text><text x="60" y="90" text-anchor="middle" fill="#555">只会续写</text>
<rect x="140" y="50" width="120" height="50" fill="#e3f2fd" stroke="#64b5f6"/><text x="200" y="72" text-anchor="middle">SFT（冷启动）</text><text x="200" y="90" text-anchor="middle" fill="#555">模板 + 示范回答</text>
<rect x="285" y="50" width="130" height="50" fill="#e8f5e9" stroke="#81c784"/><text x="350" y="72" text-anchor="middle">推理 RL（RLVR）</text><text x="350" y="90" text-anchor="middle" fill="#555">GRPO/GSPO + 校验器</text>
<rect x="440" y="50" width="110" height="50" fill="#e3f2fd" stroke="#64b5f6"/><text x="495" y="72" text-anchor="middle">再 SFT</text><text x="495" y="90" text-anchor="middle" fill="#555">拒绝采样数据</text>
<rect x="570" y="50" width="105" height="50" fill="#fff3e0" stroke="#ffb74d"/><text x="622" y="72" text-anchor="middle">通用 RL</text><text x="622" y="90" text-anchor="middle" fill="#555">奖励模型 + 规则</text>
<g stroke="#555" marker-end="url(#a15)"><line x1="115" y1="75" x2="138" y2="75"/><line x1="260" y1="75" x2="283" y2="75"/><line x1="415" y1="75" x2="438" y2="75"/><line x1="550" y1="75" x2="568" y2="75"/></g>
<text x="5" y="135" fill="#333">SFT 数据：[prompt, 回答]  →  input_ids [B, T]、labels [B, T]（prompt 位置 = -100）</text>
<text x="5" y="155" fill="#333">RL 数据：[prompt, 参考答案/测试用例]  →  每个 prompt 采 G 个回答，奖励 r [B, G]，优势 A [B, G]</text>
</svg>
<figcaption>DeepSeek-R1 与 Qwen3 报告描述的后训练阶段（两者细节不同，见正文）。</figcaption>
</figure>

两个公开报告的具体做法：

- **DeepSeek-R1**（arXiv 2501.12948）：R1-Zero 直接在 DeepSeek-V3-Base 上做组相对策略优化（Group Relative Policy Optimization，GRPO），不做 SFT，奖励只看最终答案是否正确，加上格式奖励。R1 正式版是多阶段：冷启动数据 SFT → 推理 RL（额外加了"语言一致性奖励"，按思维链中目标语言词的比例计算，用来抑制中英混杂）→ 拒绝采样（rejection sampling）造新 SFT 数据再 SFT → 覆盖通用场景的第二轮 RL（加入有用性/安全性奖励模型）。
- **Qwen3**（arXiv 2505.09388）：旗舰模型四个阶段——长思维链冷启动 SFT、推理 RL（GRPO，3,995 个"问题–校验器"对；报告写 Qwen3-235B-A22B 的 AIME'24 在 170 个 RL 步内从 70.1 升到 85.1）、思考模式融合（继续 SFT，用 chat template 里的 `/think`、`/no_think` 标记切换）、通用 RL（20 多类任务各自的打分规则）。小模型不走四阶段，而是从大模型蒸馏 logits，报告称只需四阶段方法约 1/10 的 GPU 小时。

共同点：SFT 和 RL 交替使用。SFT 便宜、稳定，负责格式和"会做什么"；RL 贵，负责在可判分任务上把正确率推高。

## 2. SFT：模板、打包与损失掩码

### 2.1 对话模板（chat template）

模型只认识 token 序列。对话被渲染成带特殊 token 的一条序列，例如 Qwen3 报告表 9 的非思考模式格式：

```text
<|im_start|>user
{query} /no_think<|im_end|>
<|im_start|>assistant
<think>

</think>

{response}<|im_end|>
```

模板是模型的接口契约：训练用什么模板，推理服务（vLLM 的 `chat_template`、HuggingFace 的 `apply_chat_template`）就必须用一模一样的模板，否则模型看到的是没见过的分布。这也是 RL 里 rollout 端和训练端必须共享同一份 tokenizer 与模板的原因。

### 2.2 损失掩码：只在回答上算交叉熵

SFT 的损失就是 [03 篇](03-training.md) 的下一个 token 交叉熵，区别只有一点：prompt 部分的 token 不计入损失。实现方式是把这些位置的 label 设成 `-100`，`F.cross_entropy(..., ignore_index=-100)` 会跳过它们。

$$
\mathcal{L}_{\text{SFT}} = -\frac{1}{\sum_t m_t}\sum_{t} m_t \log \pi_\theta(x_{t+1}\mid x_{\le t})
$$

- $x$：整条序列（prompt + 回答），shape `[T]`；
- $\pi_\theta(x_{t+1}\mid x_{\le t})$：模型在位置 $t$ 给真实下一个 token 的概率，即 logits `[T, V]` 做 softmax 后取对应列；
- $m_t\in\{0,1\}$：掩码，下一个 token 属于回答时为 1，属于 prompt 或 padding 时为 0。

为什么要掩：prompt 是用户写的，不是我们希望模型生成的内容；把它算进损失，梯度会花在"学会写用户问题"上，长 prompt 还会稀释回答 token 的权重。

```python
def sft_batch(pairs):
    seqs, labs = [], []
    for a, b in pairs:
        p, r = render(a, b), answer_ids(a, b)      # prompt token 列表、回答 token 列表(含 <eos>)
        seqs.append(p + r)
        labs.append([-100] * len(p) + r)           # prompt 位置不算损失
    x = pad(seqs, PAD); y = pad(labs, -100)        # [B, T]
    return x[:, :-1], y[:, 1:]                     # 输入去尾、标签去头：位置 t 预测 t+1
loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1), ignore_index=-100)
```

真实输出（`15_grpo.py` 第 1 段，任务是个位数加法，模板 `<user>a+b=<asst>`）：

```text
token   : ['<user>', '7', '+', '8', '=', '<asst>', '1', '5']
label   : ['-100', '-100', '-100', '-100', '-100', '1', '5', '<eos>']
参数量   : 103,184
随机初始化: 掩码后损失(只算 3 个 response token) = 3.0447; 不掩码(算全部 8 个 token) = 2.9588;  ln(V)=2.7726
SFT 80 步后 loss = 0.2762
```

8 个位置里只有 3 个参与损失。随机初始化时损失接近 $\ln V$（16 个 token 均匀猜），这是检查实现的快速手段。

生产里还有两件事：**打包（packing）**——把多条短样本拼成一条固定长度序列以减少 padding，注意力掩码要按样本边界切开，否则样本之间互相可见；**多轮对话**——通常只对每一轮 assistant 的回答算损失。DeepSeek-R1 附录 B.1 描述它的训练模块先按长度排序、分发到数据并行进程，再在每个进程内用 Best-Fit 把样本装进固定长度的块，最后让各进程块数相等，这就是 packing。

## 3. 偏好优化：RLHF 与 DPO（概念层）

SFT 只能模仿示范。对于"哪个回答更好"这种写不出标准答案、但人能比较的任务，用偏好数据：同一个 prompt $x$ 下，一个被选中的回答 $y_w$ 和一个被拒绝的回答 $y_l$。

**RLHF**：先用偏好对训练一个奖励模型（Reward Model，RM），输出标量分数；再用近端策略优化（Proximal Policy Optimization，PPO）让策略模型最大化 RM 分数，同时加 KL 惩罚让它不要离 SFT 模型太远。PPO 需要一个和策略差不多大的价值模型（critic）估计每个 token 的期望回报。于是一次迭代涉及四个模型：actor（策略）、critic、reference（参考策略）、reward model。HybridFlow 论文图 1 把 PPO 画成三段数据流：生成 → 准备（RM、reference、critic 前向）→ 训练（actor、critic 反向）。

**DPO（Direct Preference Optimization，arXiv 2305.18290）**：不训练 RM、不做采样，直接在偏好对上算一个分类损失：

$$
h(y) = \log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}
$$

$$
\mathcal{L}_{\text{DPO}} = -\log \sigma\big(\beta\,[\,h(y_w) - h(y_l)\,]\big)
$$

- $h(y)$：策略相对参考模型把回答 $y$ 的 log 概率抬高了多少，一条回答一个标量；
- $\log \pi(y\mid x)=\sum_t \log\pi(y_t\mid x, y_{<t})$：整条回答的 log 概率，一条回答一个标量；
- $\pi_{\text{ref}}$：冻结的 SFT 模型；
- $\beta$：控制偏离参考模型的强度；$\sigma$：sigmoid。

DPO 论文的梯度分析：提高 $y_w$ 的概率、压低 $y_l$ 的概率，权重是"隐式奖励把两者排反了多少"。工程上 DPO 就是 SFT 式的离线训练：每个 batch 跑策略和参考模型的前向，不需要推理引擎。

真实输出（第 5 段，7+8=，$y_w$=`15`，$y_l$=`14`，$\beta=0.1$）：

```text
π=ref 时        : loss 0.6931 (ln2=0.6931), margin 0.0000
π=GRPO 后策略时 : loss 0.6424, margin 0.1041
```

策略等于参考模型时 margin 为 0、损失为 $\ln 2$；GRPO 训练后的策略相对参考模型更偏向正确答案，margin 变正、损失下降。

DeepSeekMath 论文把 SFT、拒绝采样微调、DPO、PPO、GRPO 放进同一个梯度形式里比较：区别在于数据来源（离线固定数据还是当前策略在线采样）和每个样本的梯度系数怎么算。在线采样的数据随策略变化，这是推理模型主要用在线 RL 的原因。

## 4. RL 与可验证奖励：GRPO

### 4.0 策略梯度最小推导

后面所有 RL 损失（PPO、GRPO、DAPO、GSPO）都是同一个梯度公式加修正项。先把它推出来。

**目标**：模型 $\pi_\theta$ 对一个 prompt 采样回答 $a$，程序给奖励 $r(a)$。我们想让期望奖励变大：

$$
J(\theta) = \mathbb{E}_{a\sim\pi_\theta}[r(a)] = \sum_a \pi_\theta(a)\, r(a)
$$

问题：$a$ 是**采样**出来的离散 token 序列，采样这一步没法反向传播。但求和对 $\theta$ 求导只作用在 $\pi_\theta(a)$ 上（$r$ 与 $\theta$ 无关），再用 $\nabla \pi = \pi \nabla \log \pi$（就是 $\log$ 的导数 $\nabla\log\pi = \nabla\pi/\pi$ 移项）：

$$
\nabla_\theta J = \sum_a r(a)\,\nabla_\theta \pi_\theta(a) = \sum_a \pi_\theta(a)\, r(a)\,\nabla_\theta \log \pi_\theta(a) = \mathbb{E}_{a\sim\pi_\theta}\big[r(a)\,\nabla_\theta\log\pi_\theta(a)\big]
$$

最后一项可以**用采样估计**：采 $G$ 个回答，对每个算 $\log\pi_\theta(a)$（训练引擎一次前向，就是 SFT 里的逐 token log 概率之和），乘上奖励再平均，反向传播即可。这就是 REINFORCE。两点工程含义：

- 损失写成 `loss = -(r * logp).mean()`，形状和 SFT 的交叉熵一样，只是每条回答多了一个系数 $r$——所以 RL 训练引擎和 SFT 训练引擎是同一套代码；
- 把 $r$ 换成 $r - b$（$b$ 与 $a$ 无关，例如组内平均奖励），期望梯度不变（因为 $\mathbb{E}[\nabla\log\pi]=\nabla\sum_a\pi=\nabla 1=0$），方差变小。$r-b$ 就是"优势"，GRPO 的组均值基线就是这个 $b$。

10 行 PyTorch，4 个候选回答、只有第 3 个（下标 2）奖励为 1（[15_reinforce_toy.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/15_reinforce_toy.py)）：

```python
r = torch.tensor([0.0, 0.0, 1.0, 0.0])
theta = torch.zeros(4, requires_grad=True)                  # logits: [4]
opt = torch.optim.SGD([theta], lr=0.5)
for step in range(1, 201):
    pi = torch.softmax(theta, 0)
    a = torch.multinomial(pi.detach(), 8, replacement=True)  # 一组 G=8 个样本: [8]
    adv = r[a] - r[a].mean()                                 # 组均值做基线
    loss = -(adv * torch.log_softmax(theta, 0)[a]).mean()
    opt.zero_grad(); loss.backward(); opt.step()
```

真实输出（先用 10 万个样本核对"采样估计 = 解析梯度"，再训练）：

```text
解析 ∇E[r]        : [-0.0625, -0.0625, 0.1875, -0.0625]
采样 E[r∇logπ] 1e5: [-0.0625, -0.0625, 0.1875, -0.0625]
step   1: π(正确回答)=0.274
step  25: π(正确回答)=0.885
step  50: π(正确回答)=0.960
step 100: π(正确回答)=0.985
step 200: π(正确回答)=0.993
```

**KL 散度**：衡量两个分布差多少，$\mathrm{KL}(p\Vert q)=\sum_x p(x)\log\frac{p(x)}{q(x)}$，$\ge 0$，相等时为 0，且不对称。两 token 词表的例子：$p=[0.9, 0.1]$，$q=[0.5,0.5]$：

$$
\mathrm{KL}(p\Vert q) = 0.9\ln\tfrac{0.9}{0.5} + 0.1\ln\tfrac{0.1}{0.5} = 0.529 - 0.161 = 0.368,\qquad \mathrm{KL}(q\Vert p) = 0.511
$$

脚本输出 `KL(p||q)=0.3681  KL(q||p)=0.5108`。RL 里的 KL 项是"策略和参考模型在每个 token 位置的分布差"，用来防止模型为了奖励跑偏太远。

**重要性采样（importance sampling）**：数据是用分布 $q$ 采的，想算的却是 $p$ 下的期望。恒等式

$$
\mathbb{E}_{x\sim q}\Big[\frac{p(x)}{q(x)} f(x)\Big] = \sum_x q(x)\frac{p(x)}{q(x)}f(x) = \sum_x p(x) f(x) = \mathbb{E}_{x\sim p}[f(x)]
$$

只要 $q(x)>0$ 处都覆盖到就成立。同一个例子里 $f(x)=[x=\text{token 0}]$：直接在 $q$ 的样本上平均得 0.5005（错），乘上权重 $p/q$ 后得 0.9010（真值 0.9）。

在 RL 里，$q$ 是**采样这批数据时**的策略 $\pi_{\theta_{old}}$，$p$ 是**正在更新**的策略 $\pi_\theta$。同一批 rollout 要做多次梯度更新（或者数据来自几个版本之前的权重、来自精度不同的推理引擎）时，每个 token 乘上 $\rho=\pi_\theta/\pi_{\theta_{old}}$ 才是无偏的。但 $\rho$ 离 1 越远，估计的方差越大（某个 token $q$ 很小、$p$ 很大时权重爆炸），所以 PPO/GRPO 把 $\rho$ **裁剪**到 $[1-\varepsilon, 1+\varepsilon]$：用一点偏差换方差和稳定性。§7 的 TIS、GSPO 都是在"$\rho$ 该怎么算、怎么截"上做文章。

### 4.1 设定

RL 的术语映射到 LLM：

- 策略（policy）$\pi_\theta$：就是语言模型；
- 动作：生成一个 token；一条回答 $o$ 是一串动作；
- 奖励 $r$：回答结束后给一个标量。**可验证奖励（RL with Verifiable Rewards，RLVR）**指奖励由程序算出——数学题比对最终答案，代码题跑测试用例。DeepSeek-R1 §2.2 描述 R1-Zero 的奖励只有两类：准确性奖励（例如要求答案写在框里便于规则比对，代码用编译器和测试用例）和格式奖励；
- 优势（advantage）$A$：这条回答比"平均水平"好多少。用它而不是原始奖励，是为了让好于平均的回答概率上升、差于平均的下降。

### 4.2 从 PPO 到 GRPO

PPO 用 critic 模型逐 token 估计基线，再用广义优势估计（Generalized Advantage Estimation，GAE）算优势。critic 和 GAE 只需知道它们存在：critic 是一个和策略差不多大、输出每个位置"预期还能拿多少奖励"的模型，GAE 是用它的输出按 token 组合出优势的公式；2025–2026 年的推理 RL 主流（GRPO、DAPO、GSPO）都不用它们，本篇不展开。DeepSeekMath（arXiv 2402.03300）§4.1 提出 GRPO：**去掉 critic**，对同一个问题 $q$ 采 $G$ 个回答，用这组回答的奖励做基线：

$$
\hat A_{i} = \frac{r_i - \text{mean}(r_1,\dots,r_G)}{\text{std}(r_1,\dots,r_G)}
$$

- $r$：shape `[G]`，第 $i$ 个回答的奖励；
- $\hat A_i$：一个标量，广播到回答 $o_i$ 的每一个 token（结果监督，outcome supervision）。

省掉 critic 意味着少一个和策略同样大的模型的显存、前向、反向和优化器状态。代价是每个问题要采 $G$ 条回答。

目标函数（DeepSeekMath 式 3；DeepSeek-R1 式 1 写成序列级的简写）：

$$
\mathcal{J}(\theta)=\frac1G\sum_{i=1}^G\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big\{\min\big[\rho_{i,t}\hat A_{i},\ \text{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\hat A_{i}\big]-\beta\,\mathbb{D}_{KL}\Big\},\quad \rho_{i,t}=\frac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}\mid q,o_{i,<t})}
$$

逐项对应到张量（$N=Q\cdot G$ 条回答，最长 $R$ 个 token）：

- $\pi_\theta$ 的 logprob：训练引擎当前前向算出，`lp [N, R]`，带梯度；
- $\pi_{\theta_{old}}$ 的 logprob：生成这批数据时的策略，`old_lp [N, R]`，不带梯度。比值 $\rho$ 是重要性采样（importance sampling）权重，修正"数据由旧策略采样、梯度在新策略上算"；
- clip：比值超出 $[1-\varepsilon,1+\varepsilon]$ 且继续往优势方向走时取截断值，梯度为 0，限制一步更新的幅度。DeepSeekMath 每批只更新一次，此时 $\rho\equiv1$，clip 不起作用；一批数据切成多个 mini-batch 连续更新时才起作用；
- KL 项：防止策略离参考模型 $\pi_{ref}$（通常是 RL 开始时的模型）太远。DeepSeekMath 式 4 用逐 token 估计 $\frac{\pi_{ref}}{\pi_\theta}-\log\frac{\pi_{ref}}{\pi_\theta}-1$，恒为非负；
- $\frac{1}{|o_i|}$：先在每条回答内对 token 平均，再在回答间平均。§6 的 DAPO 会改这一点。

论文里的超参数（原文）：

| | DeepSeekMath-RL 7B | DeepSeek-R1-Zero |
|---|---|---|
| 每题采样数 $G$ | 64 | 16 |
| 最大长度 | 1024 | 32,768（8.2k 步后 65,536） |
| 学习率 | 1e-6 | 3e-6 |
| KL 系数 $\beta$ | 0.04 | 0.001 |
| 每步规模 | batch 1024，每批只更新一次 | 32 题 × 16 = 512；每次 rollout 生成 8,192 条，切成 16 个 mini-batch，只训 1 个 epoch |
| 参考模型 | — | 每 400 步换成最新策略 |

DeepSeek-R1-Zero 共训练 10,400 步（1.6 个 epoch），采样温度 1。R1 报告图 1 显示训练过程中平均回答长度持续增长——这一点直接决定了后面 rollout 系统的设计。

### 4.3 交互：组内优势计算器

点击柱子切换某个回答的奖励，观察优势如何变化。下面的小条是每个 token 实际拿到的梯度权重：长回答在原版 GRPO 下每个 token 分到的权重更小（§6 DAPO）。

试一试：选"1 对 7 错"，先预测答对那条的优势（预期约 +2.47，答错的约 −0.35），再切到"7 对 1 错"预测答错那条（预期约 −2.47），看图核对；最后选"全对"，预期所有优势为 0。

<div class="viz" id="viz-15-adv"></div>

要点：

- 全对或全错时 std 为 0，所有优势为 0，这组回答**不贡献任何梯度**，但 rollout 的算力已经花掉了；
- 1 对 7 错时，唯一答对的回答拿到很大的正优势（约 2.47），这就是 RLVR 能从稀疏奖励里学到东西的原因——它只需要模型"偶尔做对"。

### 4.4 代码：一个真实的 GRPO 循环

`15_grpo.py` 的任务：两个个位数相加，共 100 道题；小 GPT（2 层、d=64、103k 参数）先在其中 60 道题上做 80 步 SFT（会格式、半会算），然后在全部 100 道题上做 GRPO。核心循环：

```python
Q, G, EPS, BETA, MU = 16, 8, 0.2, 0.04, 2
for step in range(1, STEPS + 1):
    probs = random.choices(ALL, k=Q)
    prompts = [render(a, b) for a, b in probs for _ in range(G)]      # N = Q*G 条
    resps, _ = rollout(policy, prompts)                               # 温度 1 采样，"推理引擎"
    rew = torch.tensor([verifier(a, b, resps[i*G+j]) ...]).view(Q, G) # 规则校验：[Q, G]
    A = group_advantage(rew).view(-1, 1)                              # [N, 1] 广播到每个 token
    with torch.no_grad():
        old_lp, mask = seq_logprobs(policy, prompts, resps)           # π_old: [N, R]
        ref_lp, _ = seq_logprobs(ref, prompts, resps)                 # π_ref: [N, R]
    for _ in range(MU):                                               # 同一批数据更新 MU 次
        lp, _ = seq_logprobs(policy, prompts, resps)                  # π_θ: [N, R]，带梯度
        ratio = (lp - old_lp).exp()
        surr = torch.min(ratio * A, ratio.clamp(1 - EPS, 1 + EPS) * A)
        d = ref_lp - lp
        kl = d.exp() - d - 1                                          # 逐 token KL 估计，≥ 0
        per_tok = -(surr - BETA * kl)
        loss = ((per_tok * mask).sum(1) / mask.sum(1)).mean()         # 回答内平均 → 回答间平均
        opt.zero_grad(); loss.backward(); clip_grad_norm_(policy.parameters(), 1.0); opt.step()
```

真实输出：

```text
=== 2. GRPO 例：一组 G=8 的奖励与优势 ===
rewards : [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
advant. : [1.208, -0.725, -0.725, 1.208, -0.725, -0.725, -0.725, 1.208]

=== 3. GRPO 训练（全部 100 道题；SFT 只见过其中 60 道） ===
step  训练奖励(区间均值)  有效组比例  greedy准确率(全100题)  KL(π||ref)  裁剪比例
   0      -          -         0.50
   1    0.500     0.62          0.51             0.0257     0.107
  30    0.398     0.55          0.53             0.0844     0.009
  60    0.461     0.54          0.59             0.1711     0.000
  90    0.519     0.47          0.65             0.1946     0.000
 120    0.595     0.44          0.63             0.3168     0.009
 150    0.601     0.31          0.67             0.2308     0.003
 180    0.640     0.30          0.70             0.1229     0.048
 210    0.669     0.20          0.71             0.0695     0.033
 240    0.689     0.16          0.71             0.1394     0.021
 270    0.672     0.24          0.73             0.3506     0.000
 300    0.749     0.24          0.78             0.5677     0.003
GRPO 300 步用时 17.4s
```

怎么读这张表：

- **奖励与准确率上升**：采样奖励从约 0.4–0.5 升到 0.75，贪心解码准确率从 0.50 升到 0.78。没有任何新的标注答案，只有校验器；
- **有效组比例下降**：从 0.62 降到 0.2 左右。模型越来越会做，越来越多的组"全对"，优势为 0，rollout 白做。这正是 DAPO 的 dynamic sampling 要解决的问题，也说明 RL 后期需要更难的题；
- **KL 和裁剪比例**：KL 不是单调增长：前 120 步从 0.03 升到 0.32，180–210 步回落到 0.07–0.12，最后两个检查点又升到 0.35、0.57；整体看策略在离开 SFT 模型，但起伏很大。裁剪比例除第 1 步（0.107）外都在 0.05 以下。KL 一列是每 30 步最后一个 mini-batch 的估计，噪声较大。

## 5. 一次 RL 步骤在集群上怎么跑

上面的循环在 Mac 上一行 `rollout(policy, ...)` 就完成了。到了 671B 的 MoE 模型，每一行都是一个分布式系统。

### 5.1 四个阶段

DeepSeek-R1 附录 B.1 把它的 RL 框架分成四个模块：

1. **Rollout 模块**：prompt 均匀分发到多个 vLLM worker 生成回答。对 DeepSeek-V3 的 MoE 结构，跨节点做专家并行（Expert Parallelism，EP），热点专家放冗余副本；用多 token 预测（Multi-Token Prediction，MTP）做自投机解码，缩短**最长样本**的完成时间（[04 篇](04-inference-kv-cache.md) 的投机解码，这里的目标是长尾而不是平均延迟）。
2. **Inference 模块**：加载奖励模型和参考模型，对生成的样本做一次前向，得到模型奖励和 $\pi_{ref}$ 的 logprob。
3. **规则奖励模块**：统一接口接代码执行器、答案匹配器、格式检查器。不占 GPU 显存但耗时，异步调度与 rollout、inference 重叠。
4. **训练模块**：加载 actor（和 critic，若算法需要），算损失、更新参数；长度排序 + Best-Fit 打包；用 DeepSeek-V3 的 DualPipe 流水线并行（Pipeline Parallelism，PP）。

每个模块（规则奖励除外）结束后，模型实例从显存卸载（offload）到内存或磁盘，给下一阶段腾显存。

把这四步再加上"权重同步"放到时间轴上：

试一试：默认参数下先看"共置·同步"的利用率（25%），预测切到"分离·异步"后利用率会升到多少（预期 63%，4 步总耗时从 373 降到 124），再看图核对；然后把 partial 预算从 50% 往 20% 拉，看共置 + partial 的利用率怎么变。

<div class="viz" id="viz-15-timeline"></div>
<script src="/llm-fundamentals/assets/15-rl-step.js"></script>

动画用的是一个简化的时间模型（见图下说明），数字只用于比较趋势。默认参数下 4 步的结果：

| 部署方式 | 8 卡平均利用率 | 4 步总耗时 |
|---|---|---|
| 共置·同步 | 25% | 373 |
| 分离·同步（4+4 卡） | 16% | 491 |
| 分离·异步（槽位持续补位，落后 1 版本） | 63% | 124 |
| 共置·同步 + partial rollout（预算 50%） | 38% | 229 |

### 5.2 共置还是分离

**共置（colocated）**：同一组 GPU 先当推理引擎、再当训练引擎。Kimi K2 报告 §3.3.1：训练引擎和推理引擎在同一批 worker 上，一个工作时另一个释放或卸载 GPU 资源；中心控制器先调推理引擎生成数据，再通知训练引擎训练，然后把新参数发给推理引擎。Kimi k1.5 报告 §2.6 描述了实现（Hybrid Deployment Framework）：Megatron 和 vLLM 在同一个 pod 的不同容器里，外面套一个叫 checkpoint-engine 的 shim 进程；训练结束后 Megatron 卸载显存，vLLM 先以假权重启动、再通过 Mooncake 接收 Megatron 传来的新权重；rollout 结束后 checkpoint-engine 停掉 vLLM，Megatron 再加载回来。

- 好处：没有一组卡在另一阶段闲着；
- 代价：阶段切换开销（卸载/加载、重分片），以及 rollout 期间被最长回答拖住——同一批里大部分回答早已结束，GPU 只在为少数长回答 decode（动画里蓝色块的下降曲线）。

**分离（disaggregated）**：一组卡专做推理，另一组专做训练。HybridFlow（verl 的论文，arXiv 2409.19256）§2 指出取舍：放在不同设备上可以并行，但由于 RL 各阶段有数据依赖，会有 GPU 空闲；论文图 3 的例子里 actor 和 critic 分开放置，各有约 1/3 的 GPU 时间空闲。从动画看，分离只有在**同时**做异步时才明显划算。

**重分片（resharding）**：训练和生成的最佳并行方式不同。HybridFlow §2：训练是计算密集型，需要较大的模型并行度（例如 7B 模型在 8 卡上切 8 份）；生成是访存密集型（[05 篇](05-gpu-performance-model.md)），更适合较小的模型并行度 + 多副本（例如切 2 份、复制 4 次）。它的 3D-HybridEngine 在训练和生成之间完成 actor 的重分片，论文称零冗余显存、通信开销显著降低；整个系统相对当时的基线吞吐提升 1.53×–20.57×。

### 5.3 权重同步

每个训练步结束后，新权重要从训练引擎（按 FSDP/Megatron 方式切分）传到推理引擎（按张量并行（Tensor Parallelism，TP）/EP 切分）。规模到 1T 参数时这本身就是个系统问题。Kimi K2 报告 §3.3.2：

- rollout 期间训练引擎的参数卸载在 DRAM，恢复训练只是一次 H2D 传输；难点在推理引擎要拿到切分方式不同的新参数；
- 用网络文件系统做重分片和广播不可行，所需聚合带宽达到每秒数 PB；
- 做法：在训练节点上共置一个分布式 checkpoint engine，每个 worker 从训练引擎拿本地参数，然后**把完整参数在所有 checkpoint engine worker 之间广播**，推理引擎只取自己需要的分片；按参数逐个流水线传输以控制显存；
- 广播完整参数比"只传需要的"多传好几倍数据，但设计更简单、同步开销更小、带宽利用更好。报告称一次完整参数更新不到 30 秒。

K2 附录 G 给了 checkpoint engine 的流水线细节：每张 GPU 上有三个等大的缓冲区——一个 H2D 缓冲区（从主机内存拷入卸载的参数）和两个 IPC 缓冲区（通过 CUDA IPC 共享给同机的推理引擎，推理引擎直接读同一块物理显存）。理论上是三段流水：H2D 拷入 → 广播到所有设备 → 推理引擎从另一个 IPC 缓冲区重新加载。但在 H800 集群上 H2D 和广播同时跑会把共享的 PCIe 打满，三段塌缩成串行，所以实际用两段：先全体做一次同步 H2D，再让广播和重新加载并行。

**几种同步机制**（按"训练和推理在不在同一批 GPU 上"分）：

| 机制 | 用在 | 数据路径 | 出处 |
|---|---|---|---|
| CUDA IPC 共享显存 | 共置：训练和推理在同一 GPU | 训练进程把参数放进 IPC 缓冲区，推理引擎按句柄直接读，不走网络 | Kimi K2 附录 G |
| NCCL 广播 | 分离：生成卡与训练卡不同 | 训练 rank 经 NVLink/InfiniBand 把参数广播到推理 rank | verl one-step-off 文档（"NCCL Parameter Synchronization"） |
| 共享存储 + 增量 | 跨集群/跨数据中心的分离 | 训练端把与上一版的差（XOR 编码、zstd 压缩、逐张量校验和）写到共享文件系统，推理端拉取、在本地 NVMe 的检查点上原地应用，再走引擎普通的"从磁盘加载"接口 | slime 文档 Delta Weight Sync |

**成本估算**（理想下界，只算字节/带宽，不含格式转换和重分片开销）：BF16 权重字节 = 参数量 × 2。

| 模型 | BF16 字节 | 一个 8 卡推理节点经 8×400 Gb/s IB（≈400 GB/s）收全量 | 从 10 GB/s 共享存储读全量 |
|---|---|---|---|
| 8B 稠密 | 16 GB | 0.04 s | 1.6 s |
| 235B MoE（Qwen3-235B-A22B） | 470 GB | 1.2 s | 47 s |
| 1T MoE（Kimi K2 量级） | 2.08 TB | 5.2 s | 208 s |

网卡带宽和存储带宽是假设值（H100/H800 集群常见每 GPU 一张 400 Gb/s 网卡）；实测会比下界大几倍——K2 报告的"不到 30 秒"包含 H2D、广播、推理引擎重新加载和同步。两个结论：小模型的权重同步可以忽略；万亿参数时它是几十秒量级，和一次 rollout（分钟级）相比不可忽略但不是瓶颈；走共享存储的全量同步对大模型太慢，所以 slime 才做增量（文档说明：未变化的字节 XOR 后为 0，被 zstd 压掉）。

### 5.4 异步与 off-policy

同步 RL 里，rollout 和训练互相等待。verl 的 one-step-off 文档给了真实数字：DAPO 训练 32B 模型时 rollout 约占总时间 70%，加卡也压不短（长尾回答决定 rollout 时间）。做法：把 GPU 切成生成组和训练组，训练第 $i$ 批时生成组已经在用**上一版**权重生成第 $i+1$ 批，每步开始前用 NCCL 同步一次权重。文档的实验（16 张 H20，4 卡生成 + 12 卡训练，Qwen2.5-Math-7B，DAPO，vLLM）：

| 训练方式 | 引擎 | 总耗时 |
|---|---|---|
| 共置·同步 | vLLM + FSDP2 | 19h18m |
| one-step-off 异步 | vLLM + FSDP2 | 15h34m（快 23%） |
| 共置·同步 | vLLM + Megatron | 18h21m |
| one-step-off 异步 | vLLM + Megatron | 13h06m（快 40%） |

代价是数据落后一个版本（off-policy）：$\pi_{\theta_{old}}$ 不再等于当前策略，$\rho$ 不再恒为 1，这就是 4.0 节重要性采样和裁剪要处理的情况。落后越多（AReaL 的 $\eta$，§6）方差越大。所以异步程度是一个"吞吐 vs 训练稳定性"的旋钮，论文要报它。

### 5.5 奖励与沙箱服务

奖励计算本身是一组独立服务，规模上来后和 rollout 一样需要调度：

- **规则/程序奖励**：答案匹配、格式检查只占 CPU、很快；代码题要跑测试用例，需要隔离的执行环境。DeepSeek-R1 附录 B.1 把它做成统一接口的独立模块，与 rollout、inference 异步重叠。
- **真实沙箱**：Kimi K2 §3.3 写到，模拟环境可扩展但保真度有限，所以在编码和软件工程任务上补充**真实执行沙箱**：运行真实代码、与真实开发环境交互、以测试通过率等客观指标给奖励。agentic rollout 是多轮的：模型调用工具 → 沙箱执行 → 结果回填上下文 → 继续生成，单条轨迹可能要几分钟，所以 K2 用 partial rollout 和统一的 Gym 式环境接口。
- **模型奖励**：奖励模型或参考模型的前向是 GPU 负载，R1 把它放在 Inference 模块里统一调度。
- **框架接口**：slime 把自定义生成函数作为扩展点，多轮循环、工具调用、环境/沙箱交互和基于校验器的奖励都在里面实现，产出的样本走同一条 Data Buffer 路径进入训练。

沙箱服务的设计要点和普通 RPC 服务相同：隔离（容器/微虚拟机）、超时、并发上限、失败重试与幂等、结果缓存；额外一条是**判分必须确定**，同一回答两次判分结果不同，会直接变成奖励噪声。


<div class="callout prod"><strong>生产中怎么做：</strong>
<ul>
<li><strong>DeepSeek-R1</strong>：rollout 用 vLLM（EP + 冗余专家 + MTP 自投机），训练用 DualPipe；阶段间卸载显存；规则奖励异步重叠（附录 B.1）。</li>
<li><strong>Kimi k1.5 / K2</strong>：共置部署；k1.5 报告 §2.6 称迭代层面是同步的（每轮先 rollout 再训练），但 rollout 阶段内各 rollout worker 异步运行，配合 partial rollout 让短任务不必等长轨迹；Megatron + vLLM，checkpoint engine 广播权重（K2 全量更新 &lt;30 秒）；长回答用 partial rollout；agentic 任务用参照 OpenAI Gym 设计的统一环境接口（K2 §3.3）。</li>
<li><strong>Qwen3</strong>：推理 RL 用 GRPO，报告提到"大 batch、每题多 rollout、off-policy 训练提高样本效率"，并控制熵稳步上升或保持稳定；GSPO 论文称 GSPO 用于最新的 Qwen3 模型。</li>
<li><strong>开源框架</strong>（只列论文/文档里写的）：verl（HybridFlow）对接 FSDP、Megatron-LM 训练与 vLLM、SGLang rollout，支持灵活的设备映射；2026/11 起主线只保留 V1 trainer，全异步与 one-step-off 训练器移到 verl-recipe。OpenRLHF 基于 Ray + vLLM + DeepSpeed + Transformers，论文称相对对比框架有 1.22×–1.68× 加速。slime（THUDM）连接 Megatron 训练与 SGLang rollout，数据生成、奖励、校验器反馈、环境交互都走同一条 training / rollout / Data Buffer 路径，有 fully_async 示例用于长尾 agentic 生成。NeMo-RL 支持 SFT/DPO/GRPO，Automodel 与 Megatron Core 两种后端，vLLM/SGLang/Megatron 推理，支持异步 rollout 与 replay buffer；其 README 列出 Qwen4-35B-A3B 的 GRPO 早期支持（4 个 GB200 节点、共置 BF16 vLLM 生成、router replay）。</li>
</ul></div>

## 6. 长尾：回答长度决定 rollout 时间

推理 RL 的回答长度分布有很长的尾巴（R1-Zero 的最大长度到了 65,536）。同步 RL 中，一批 rollout 的时间等于**最长那条**回答的时间；训练又必须等 rollout 结束。系统和算法两边都有应对。

**系统侧**：

- **Partial rollout（Kimi k1.5 §2.6.2）**：给每条轨迹设固定的输出 token 预算，超出的把未完成部分存进 replay buffer，下一轮继续写；rollout worker 异步运行，有的在写长轨迹时，其他的可以接新的短任务。只有当前轮生成的片段需要 on-policy 计算，之前的片段从 buffer 复用；训练时部分片段可以不计入损失。还做重复检测，发现重复就提前终止并可加惩罚。Kimi K2 在 agentic rollout 中继续使用这一技术。
- **全异步（AReaL，arXiv 2505.24298）**：生成和训练完全解耦，rollout worker 不停地生成，训练 worker 凑够一个 batch 就更新。用参数 $\eta$ 限制每个训练 batch 的最大陈旧度（staleness）：提交新生成请求前检查 $\lfloor (N_r-1)/B\rfloor \le i+\eta$（$N_r$ 是已生成轨迹数，$B$ 是训练 batch，$i$ 是当前策略版本），$\eta=0$ 就退化为同步 RL。另有可中断的 rollout worker、变长输出的动态 batching、并行奖励服务，以及针对陈旧样本改造的 PPO 变体。论文称相对同步系统最高 2.77× 训练加速，最终效果持平或更好。
- **调度与解码加速**：DeepSeek-R1 用 MTP 投机解码缩短最长样本；[07 篇](07-serving-systems.md)的连续批处理让结束的槽位立刻接新请求，这是动画里"持续补位"能实现的前提。

**算法侧（DAPO，arXiv 2503.14476）**：基于 verl，在 Qwen2.5-32B 底座上达到 AIME 2024 50 分，论文称只用了 DeepSeek-R1-Zero-Qwen-32B 一半的训练步数。四个改动：

1. **Clip-Higher**：把上下裁剪分开，$\varepsilon_{low}=0.2$、$\varepsilon_{high}=0.28$。原因：$\varepsilon=0.2$ 时，概率 0.01 的 token 一步最多涨到 0.012，概率 0.9 的 token 上限是 1.08（等于不受限），低概率的"探索"token 很难被抬起来，导致熵塌缩（entropy collapse）；
2. **Dynamic Sampling**：过采样，丢掉全对和全错的组，直到 batch 填满有效组——对应上面实验里"有效组比例"下降的问题。代价是每步 rollout 量不固定；
3. **Token 级损失**：把原版的"回答内平均 → 回答间平均"改成全部 token 一起平均，长回答里的每个 token 不再被稀释（优势计算器里的蓝条 vs 紫条）；
4. **Overlong Reward Shaping**：对超长被截断的回答，不直接给惩罚奖励（合理但没写完的推理会被冤枉），而是在 $[L_{max}-L_{cache}, L_{max}]$ 区间内按长度线性加惩罚，超过 $L_{max}$ 给 −1。

## 7. 训练/推理数值不一致

GRPO 公式里的 $\pi_{\theta_{old}}$ 应当就是"采样这批数据的策略"。但生产中采样在 vLLM/SGLang 里做（不同的 kernel、batch 形状，可能还用 FP8），训练在 FSDP/Megatron 里做。同一份权重，两边算出的 token 概率不一样。

Yao 等人的博客《Your Efficient RL Framework Secretly Brings You Off-Policy RL Training》（2025-08，verl 中 vLLM 采样 + FSDP 训练）指出：两边共享参数，却会给出明显不同的 token 概率，个别 token 甚至一边是 1、一边是 0；这让本应 on-policy 的 RL 实际变成了 off-policy。

在我们的小模型上复现这个现象：用 bfloat16 采样（"推理引擎"）、float32 重算（"训练引擎"），同一条回答：

```text
=== 4. 采样端用 bfloat16、训练端用 float32：同一权重、同一回答，logprob 不同 ===
response token 数 156; |Δlogprob| 均值 2.20e-03, 最大 3.87e-02
ratio π_train/π_sample: min 0.9652  max 1.0394
TIS 权重 = min(ratio, C=2.0)：被截断的 token 数 0；权重均值 0.9996
```

2 层、103k 参数的模型上，单个 token 的概率比已经偏离 4%。

修正方法（只写读到的）：

- **训练端重算 $\pi_{old}$**：GSPO 论文 §5.4 写到，因为训练引擎（如 Megatron）和推理引擎（如 SGLang、vLLM）有精度差异，实践中通常用训练引擎重新计算采样回答在旧策略下的 likelihood——我们代码里的 `old_lp` 就是这么做的。这只让 $\rho$ 在训练端内部自洽，没有修正"数据其实来自 $\pi_{sampler}$"这一偏差；
- **截断重要性采样（TIS）**：在梯度上再乘一个权重 $\min\big(\frac{\pi_{learner}}{\pi_{sampler}}, C\big)$。verl 的 Rollout Correction 文档：token 级权重 $\rho_t=\pi_{old}(t)/\pi_{rollout}(t)$，用 `.clamp(max=rollout_is_threshold)` 截断（默认阈值 2.0，token 级常用 1.5–5.0）；也支持序列级权重（逐 token 比值连乘）和拒绝采样（比值超出区间的 token/序列直接从掩码中去掉）。文档特别指出一个常见实现错误：忽略真实的 rollout 策略，假定 $\pi_{old}=\pi_{rollout}$。据该博客的更新列表，verl、slime、OpenRLHF、SkyRL 等已集成 TIS；
- **MoE 的路由漂移（GSPO §5.3）**：Qwen3-30B-A3B-Base（48 层）上，每次梯度更新后对同一个 rollout 样本，新策略激活的专家约有 10% 与旧策略不同，token 级比值剧烈波动。Qwen 之前用 **Routing Replay**——缓存 $\pi_{old}$ 的激活专家，算比值时在 $\pi_\theta$ 中重放同样的路由。GSPO 称其序列级目标不再需要这一策略。NeMo-RL 与 verl 的新闻里出现的 router replay 是同一类做法；
- **GSPO（arXiv 2507.18071）**：把重要性比值改为序列级、长度归一化的 $s_i(\theta)=\big(\frac{\pi_\theta(y_i\mid x)}{\pi_{\theta_{old}}(y_i\mid x)}\big)^{1/|y_i|}$，对整条回答裁剪。论文称序列级 likelihood 对精度差异更宽容，**有可能直接用推理引擎返回的 likelihood，省掉训练端重算**，这对 partial rollout、多轮 RL 和训练/推理分离的框架尤其有用；
- **从根上消除**：verl 2026/05 发布 vexact，用批不变（batch-invariant）kernel 并与 FSDP 共享模型定义，目标是零不一致的 rollout（据 verl README）。

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>在 1 节点 8×H100 上用 verl 跑小模型（如 Qwen3 小尺寸）的 GSM8K GRPO 示例，分别记录：(1) 共置模式下 rollout / 奖励 / 训练 / 权重同步各阶段耗时与回答长度分布；(2) vLLM 返回的 logprob 与 FSDP 重算的 logprob 之差（逐 token 绝对值的均值、最大值）；(3) 打开与关闭 rollout correction（token 级 TIS，阈值 2.0）的奖励曲线。把三组真实数字填进 §5–§7。</div>

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>用 slime（Megatron + SGLang）或 verl-recipe 的 fully_async 训练器做 4+4 卡分离 + 异步对照，记录 GPU 利用率与每步耗时，验证上面动画里的趋势。</div>

## 读论文时怎么定位

RL 论文大致落在三层，判断方法和 [14 篇](14-reading-papers.md) 一致：

| 层 | 例子 | 改的是什么 | 要问的问题 |
|---|---|---|---|
| 目标函数/优势估计 | GRPO、DAPO、GSPO | 损失里每个 token 的系数怎么算 | 基线是原版 GRPO 还是带了 DAPO 常用修正的版本？比较时 rollout 数和训练算力是否对齐？MoE 上是否用了 routing replay？ |
| 数据与奖励 | 难度过滤、dynamic sampling、过长惩罚、奖励模型/规则 | 喂给优势的 $r$，以及哪些组进 batch | 奖励能不能被钻空子（reward hacking）？校验器的误判率？ |
| 系统 | HybridFlow、partial rollout、AReaL 异步、checkpoint engine、TIS/vexact | 时间线、放置、数据新鲜度、数值一致性 | 加速比是在同样 GPU 数下比的吗？引入了多少 off-policy？有没有对应的算法修正，最终精度是否持平？ |

几个具体的判断点：

- **看算力而不是步数**：DAPO 用"步数减半"，GSPO 用"训练算力"作横轴。dynamic sampling 每步要多采样，步数少不等于算力少。
- **看有效组比例和熵曲线**：一个方法如果提升来自"让更多组有非零优势"，它和 dynamic sampling 是同一类改动。
- **看 on/off-policy 程度**：异步、partial rollout、replay buffer、低精度 rollout 都会让数据偏离当前策略。论文应说明陈旧度上界（如 AReaL 的 $\eta$）和用了什么修正。
- **离生产多远**：只在小稠密模型、简单数学集上验证的目标函数改动，在 MoE + 长思维链上未必成立（GSPO 正是在 MoE 上碰到 GRPO 不稳定）。

## 动手练习

在临时目录里运行。

**练习 1：掩码对 SFT 的影响。** `python 15_grpo.py --sft-only` 与 `python 15_grpo.py --sft-only --no-mask` 对比。**预期：**（本机实测，固定种子应完全一致）掩码版 SFT 80 步后 loss 0.2762、全 100 题贪心准确率 0.50（见过的 60 题 0.83、没见过的 40 题 0.00）；不掩码版 loss 0.9005、贪心准确率 0.23（60 题 0.38、40 题 0.00）。

<details markdown="1"><summary>参考解答</summary>

```text
[sft-only] no_mask=False: SFT 见过的 60 题贪心准确率 0.83，未见过的 40 题 0.00
[sft-only] no_mask=True:  SFT 见过的 60 题贪心准确率 0.38，未见过的 40 题 0.00
```

不掩码时 loss 反而更高（0.9005 vs 0.2762），因为损失里多了 prompt 中 `a`、`b` 两个随机数字（每个约 $\ln 10 = 2.30$ 的不可约损失），它们把平均值抬高了；同时同样 80 步的梯度有一大半花在"预测用户会出什么题"上，答案部分学得更少，准确率从 0.50 掉到 0.23。两种设置在没见过的 40 题上都是 0：80 步 SFT 只学会了背答案，泛化要靠后面的 GRPO（默认设置 300 步后全 100 题升到 0.78）。
</details>

**练习 2：KL 与裁剪。** `python 15_grpo.py --beta 0 --mu 4 --lr 1e-3`（去掉 KL、每批更新 4 次、学习率 1e-3）。**预期：**（本机实测，固定种子应完全一致）第 1 步裁剪比例 0.295、KL 5.25；30–120 步裁剪比例 0.088–0.154；KL 在第 180 步出现 26.7 的尖峰；有效组比例最后 0.09（第 210 步最低 0.06）；300 步后贪心准确率 0.67，低于默认的 0.78。

<details markdown="1"><summary>参考解答</summary>

去掉 KL、每批更新 4 次、学习率大 3 倍，每次更新走得更远：裁剪比例从默认的 <0.05 升到 0.1 量级，说明 $\rho$ 频繁跑出 $[0.8, 1.2]$；KL 尖峰说明策略一度离参考模型很远（某些 token 的分布塌到接近确定）。有效组比例掉到 0.09 意味着大多数组全对或全错——策略变得很确定，探索没了，最终准确率反而更低。这是"熵塌缩"的小型复现，也是 DAPO 用 Clip-Higher 的动机。
</details>

**练习 3：Dynamic sampling。** `python 15_grpo.py --dynamic`（每步采 2× 的题，只保留组内奖励有差异的组，最多 16 组）。**预期：**（实测）有效组比例 1.00（第 300 步区间 0.97），第 90 步贪心准确率 0.70（默认 0.65）、第 150 步 0.70（默认 0.67），第 300 步 0.78（与默认相同）；累计采样回答 76,800 条，是默认 38,400 条的 2 倍。

<details markdown="1"><summary>参考解答</summary>

```text
  90    0.717     1.00          0.70             0.4050     0.020
 150    0.796     1.00          0.70             0.9887     0.013
 300    0.806     0.97          0.78             2.9499     0.050
GRPO 300 步用时 14.3s，累计采样回答 76800 条
```

按步数看，dynamic sampling 前中期领先 3–5 个百分点；按累计采样量看，它用 2 倍 rollout 只换来相同的最终准确率。这就是"看算力而不是步数"的含义。另外 KL 升得更快（第 300 步 2.95 vs 0.57）：每步都是有梯度的组，策略移动得更快。
</details>

**练习 4：Token 级损失。** `python 15_grpo.py --token-loss`（DAPO 式：所有 token 一起平均）。**预期：**（实测）第 300 步贪心准确率 0.74（默认 0.78），中间检查点与默认相差 ≤ 0.04——这个任务回答只有 2–3 个 token，两种聚合几乎等价，差异主要是随机性。然后在优势计算器里把某条回答长度改成 2000，看蓝条和紫条的差别。

<details markdown="1"><summary>参考解答</summary>

回答长度为 2 或 3 时，"回答内平均再平均"和"全部 token 平均"给每个 token 的权重只差 3/2 倍以内，所以曲线接近（0.74 vs 0.78 在单种子噪声内）。长度 2000 vs 200 时，原版 GRPO 里长回答每个 token 的权重是短回答的 1/10，长回答里的错误几乎不受惩罚、正确的长推理也几乎不被奖励；token 级平均把这个比例拉回 1。所以这个改动只在长思维链上重要。
</details>

## 自检：你现在应该能

- 从 $J=\sum_a\pi_\theta(a)r(a)$ 推出 $\nabla J=\mathbb{E}[r\nabla\log\pi]$，并说明为什么减去基线不改变期望梯度；
- 手算 $p=[0.9,0.1]$、$q=[0.5,0.5]$ 的两个方向的 KL，并解释 GRPO 里 $\rho$ 和 clip 分别在修正什么；
- 写出 GRPO 损失中每个张量（`lp`、`old_lp`、`ref_lp`、`A`、`mask`）的形状和它来自哪个系统组件；
- 画出共置同步、分离异步两种部署的时间线，说出各自的 GPU 空闲来自哪里，以及 one-step-off 的代价；
- 给定参数量和网络/存储带宽，估算一次权重同步的下界，并说出 CUDA IPC、NCCL 广播、共享存储增量三种机制分别适用的部署方式。

## 延伸阅读

- Shao et al., DeepSeekMath（GRPO 原文，§4）：https://arxiv.org/abs/2402.03300
- DeepSeek-AI, DeepSeek-R1（§2 GRPO 与奖励，附录 B.1 RL 基础设施）：https://arxiv.org/abs/2501.12948
- Rafailov et al., Direct Preference Optimization：https://arxiv.org/abs/2305.18290
- Yu et al., DAPO：https://arxiv.org/abs/2503.14476
- Qwen Team, Group Sequence Policy Optimization（GSPO）：https://arxiv.org/abs/2507.18071
- Qwen Team, Qwen3 Technical Report（§4 后训练）：https://arxiv.org/abs/2505.09388
- Kimi Team, Kimi k1.5（§2.6 RL 系统、partial rollout、hybrid deployment）：https://arxiv.org/abs/2501.12599
- Kimi Team, Kimi K2（§3.3 RL 基础设施、checkpoint engine）：https://arxiv.org/abs/2507.20534
- Sheng et al., HybridFlow（verl）：https://arxiv.org/abs/2409.19256 ；代码 https://github.com/volcengine/verl
- verl Rollout Correction 文档（TIS / 拒绝采样）：https://verl.readthedocs.io/en/latest/algo/rollout_corr.html
- Yao et al., Your Efficient RL Framework Secretly Brings You Off-Policy RL Training：https://fengyao.notion.site/off-policy-rl
- Fu et al., AReaL（全异步 RL）：https://arxiv.org/abs/2505.24298
- Hu et al., OpenRLHF：https://arxiv.org/abs/2405.11143
- slime：https://github.com/THUDM/slime （[Delta Weight Sync 文档](https://github.com/THUDM/slime/blob/main/docs/en/advanced/delta-weight-sync.md)）；NeMo-RL：https://github.com/NVIDIA-NeMo/RL
- verl One Step Off Policy Async Trainer 文档：https://verl.readthedocs.io/en/latest/advance/one_step_off.html
