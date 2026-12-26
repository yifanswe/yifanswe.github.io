# 「大模型原理与基础设施」写作规范（所有作者必须遵守）

## 读者画像
- 资深后端/产品工程师（Staff 级），Python/Java/C++ 熟练，懂分布式系统、缓存、数据库、RPC。
- 本科学过线性代数和微积分，但十几年没用：记得"矩阵乘法"这个词，不记得细节；**不懂机器学习**（Staff 经验 ≠ ML 基础）。
- 目标：两周（每天 6 小时）掌握 LLM 训练/推理全链路，能读新论文并判断它和生产做法的差别与 tradeoff，能上手训练/推理 infra 的开发与维护。
- 偏好：直接讲计算图、张量形状（shape）、代码和真实数字；**反感类比**（不要"注意力就像图书馆找书"这类比喻）；要知道"为什么这样设计"和"生产里实际怎么做"。

## 语言
- 正文中文，自然、易读，像资深工程师给同事讲解。避免不常用的汉语缩写、内部行话、翻译腔。
- **关键术语首次出现必须中英双语**，格式：键值缓存（Key-Value Cache，KV Cache）。之后可只用常用形式（通常英文缩写）。非常规中文译名也要附英文。
- **严禁无意义的代号或抽象名词**：不要自造"X 范式""Y 原理""三层心智模型"之类标签；不要用 A/B/C、方案甲乙之类代号指代具体东西，直接说名字。
- 不写空洞的开场白和总结；不写"值得注意的是""本质上"之类填充。结论先行。

## 数学
- 每个公式出现前先说它要算什么，出现后逐个解释符号和 shape。公式只放必要的。
- 行内 `$...$`，独立 `$$...$$`（KaTeX 渲染）。不要在 `$` 内用 Markdown 语法。人民币/美元符号写成"美元"文字，避免误识别为公式。
- 推导配有解释作用的图（SVG 或交互）。

## 代码
- 嵌入正文的只放核心片段（通常 5–40 行），完整可运行文件放 `llm-fundamentals/code/<编号>_<名字>.py`，正文给链接 `https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/<file>`。
- 必须能在 Mac（Apple Silicon）上运行：PyTorch（优先 `mps`，回退 `cpu`）+ numpy + matplotlib。
  本机验证用：`/Users/f/.hermes/workspace/deliverables/llm-fundamentals/venv/bin/python`（torch 2.8, numpy, matplotlib 已装）。
  **你写的每个代码文件都必须真的跑通**，运行时间控制在 Mac 上 5 分钟内；把真实输出（数字）写进正文，不能编。
- 代码注释写清每个张量的 shape，例如 `# q: [batch, heads, seq, head_dim]`。
- 需要 NVIDIA GPU 的内容（Triton kernel、vLLM 实测、多卡分布式实测）：讲清原理，给出代码骨架或官方链接，并用
  `<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>……</div>` 标出，后续补。

## 图与动画
- 交互图：在 Markdown 中写原生 HTML `<div class="viz" id="唯一id"></div>`，并
  `<script src="/llm-fundamentals/assets/<编号>-<名字>.js"></script>`。JS 文件放 `llm-fundamentals/assets/`，
  纯原生 JS + SVG/Canvas，无外部依赖，只操作自己的 id，移动端宽度可用（宽度自适应）。
- 每篇至少 1 个交互图或动画，外加若干静态 SVG（可以内联 `<figure><svg>…</svg><figcaption>…</figcaption></figure>`，或存为 `assets/*.svg`）。
- 图里文字用中文，标注 shape 与数值。

## 结构（每篇）
1. 这一篇解决什么问题、读完能做什么、预计用时（阅读+动手）。
2. 正文：直觉 → 图 → 公式 → 代码 → 真实数字。
3. `<div class="callout prod"><strong>生产中怎么做：</strong>…</div>`：2026 年主流系统（vLLM、SGLang、Megatron、DeepSeek/Qwen/Kimi 技术报告等）实际做法。
4. "读论文时怎么定位"小节：这一层常见的改进论文在改什么、核心 tradeoff 是什么、怎么判断它离生产多远。
5. 动手练习（2–4 个，带预期结果）。
6. 延伸阅读：原论文/官方文档链接（只列你核实过存在的）。
- 篇间互链用 `[文字](NN-slug.md)` 或 `[文字](NN-slug.md#锚点)`，构建时自动改写。

## 参考公开教程
- 有优质公开教程的主题（Karpathy Zero-to-Hero/nanoGPT、Stanford CS336、The Annotated Transformer、3Blue1Brown、Lilian Weng、Songlin Yang 博客、vLLM/SGLang 文档、Hugging Face Ultra-Scale Playbook 等），先实际读，借鉴其讲解顺序和方式，在延伸阅读中注明；再用最新生产做法补充。
- 生产/前沿技术细节必须基于完整阅读原论文/技术报告/官方文档的相关章节，不得凭记忆或猜测；没读到原文就不写细节。

## 事实核查
- 论文数字、模型结构参数、API 名称必须查原始来源（arXiv、官方博客、官方仓库）后再写，必要时在文中链接来源。
  不确定就不写具体数字，或明确写"据某报告自述"。今天是 2026-12-26，前沿内容以 2025–2026 技术报告为准（见下方已核实资料）。
- 已核实资料（可直接引用）：
  - DeepSeek-V4 技术报告 arXiv 2606.19348：CSA（每 m 个 token 压成一条 KV 再做 DSA 稀疏）+ HCA（m'≫m 的重压缩）交错；1M 上下文下单 token FLOPs 为 V3.2 的 27%、KV cache 为 10%；mHC；Muon。
  - Qwen3.8-Flash-Next 架构报告 arXiv 2608.30320：Gated DeltaNet 与全注意力 3:1 分层混合；全注意力层在继续预训练时换为 QSA（微块平均池化压缩的轻量索引器打分、top-k）；QSA 在 512K–1M RULER 90.08→93.00。
  - Kimi Linear arXiv 2510.26692：KDA（细粒度门控的 Gated DeltaNet）与 MLA 3:1 分层混合；KV 最多减 75%，1M 解码吞吐最高 6 倍。
  - Qwen4-35B-A3B 单卡 H100 部署分析 arXiv 2612.17856：GDN 线性注意力 + 稀疏注意力 + 256 专家 MoE + n-gram 嵌入表 + MTP；vLLM/SGLang/llama.cpp 对比。
  - Quest（ICML 2024）：每页 K 的逐维 min/max，上界打分选页。MoBA（Moonshot 2025）：块均值门控 top-k。

## 技术约束
- 源文件：`tools/llm_fundamentals/src/NN-slug.md`，开头 front matter：
  ```
  ---
  title: 标题
  desc: 一句话描述（列表页显示）
  date: 2026/12/26
  ---
  ```
- 构建：`/Users/f/.hermes/workspace/deliverables/llm-fundamentals/venv/bin/python tools/llm_fundamentals/build.py`（在仓库根目录运行；会报告断链）。
- 不要 git commit/push，不要改其他分组和全站 CSS/JS；只写你负责的 src、assets、code 文件。

## 全套文章清单（编号-slug：标题）— 互链用
- 00-overview：总览：一个请求从文本到输出经过什么
- 01-linear-algebra-refresher：线性代数速回：只复习用得到的部分
- 01a-ml-basics：机器学习从零开始：参数、损失与梯度下降（数据/标签、模型与参数、损失、梯度下降、神经网络、过拟合）
- 15-post-training-rl：后训练与强化学习：SFT、GRPO 与 rollout 基础设施
- 原则补充：先讲 2026 生产主干，历史演化只保留解释当前机制所必需的部分；主例子用 DeepSeek-V4、Qwen3.8-Flash-Next/Qwen4、Kimi Linear 等前沿模型（核实 config/报告），Llama-3.1-8B 只作次要参考。
- 02-gpt-from-scratch：从零写一个 GPT：注意力、MLP、残差与归一化
- 03-training：训练是怎么跑起来的：损失、反向传播、优化器与混合精度
- 04-inference-kv-cache：推理：prefill、decode、KV 缓存、采样与投机解码
- 05-gpu-performance-model：GPU 性能模型：显存层次、算术强度与 roofline
- 06-flashattention：FlashAttention：分块计算与在线 softmax
- 07-serving-systems：推理服务系统：PagedAttention、连续批处理与前缀缓存
- 08-distributed-training：分布式训练：数据、张量、流水线、专家与序列并行
- 09-mixture-of-experts：混合专家（MoE）：路由、负载均衡与通信
- 10-positional-encoding-long-context：位置编码与长上下文：RoPE 与 YaRN
- 11-kv-compression：KV 压缩：GQA、MLA、KV 量化与 DeepSeek-V4 的 CSA/HCA
- 12-sparse-attention：稀疏注意力：从 StreamingLLM、Quest 到 DSA、QSA、MoBA
- 13-linear-attention-hybrid：线性注意力与混合架构：DeltaNet、Gated DeltaNet、KDA
- 14-reading-papers：怎么读一篇新论文：定位改动、对照生产、拆解 tradeoff（以 HorizonKV 为案例）

时间预算：两周核心路线 12 天 × 7 小时 ≤ 84 小时（见 00 篇路线图），超出部分放扩展阅读。每篇开头标明预计用时。
新增篇：16-quantization、17-profiling-debugging-eval、18-capstone，可正常互链。
每篇必须有：`## 这一篇解决什么问题` 开头、`## 自检：你现在应该能`、练习带实测预期数字与 `<details markdown="1">` 参考解答（不要放在列表项里）、交互图旁“试一试”。全系列符号表与行向量约定见 00 篇。
旧预算（作废）：00+01 第 1 天；02 第 2 天；03 第 3 天；04+05 第 4 天；06 第 5 天；07 第 6 天；08+09 第 7 天；10+11 第 8 天；12+13 第 9 天；14 第 10 天。
