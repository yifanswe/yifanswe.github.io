---
title: 从零写一个 GPT：注意力、MLP、残差与归一化
desc: 用 250 行 PyTorch 写一个现代结构的小 GPT（RMSNorm、pre-norm、SwiGLU、手写因果注意力），在 Mac 上 5 分钟训练完，逐个张量讲清 shape。
date: 2026/12/26
---

## 这一篇解决什么问题

把"大模型"拆成能数清每个参数的零件。读完你能：

- 说出一个 token 从整数 id 到下一个 token 的概率分布，中间每一步张量的 shape；
- 手写因果注意力，并和 PyTorch 官方实现对到 1e-7；
- 用公式算出一个模型的参数量，和代码、和 Qwen3-8B / Llama-3.1-8B 的 `config.json` 对上；
- 写出并训练一个最小字节级 BPE 分词器，说清词表大小、聊天模板和特殊 token 在生产里怎么出错；
- 在 Mac 上训练一个 182 万参数的字符级 GPT，并用消融实验说出注意力、MLP、残差、归一化各让 loss 降了多少。

**运行时间：** `python 02_gpt.py` 默认 2000 步，在 M 系列 Mac 上约 5 分钟（本机实测 289–322 s）；只想先看通流程，用 `python 02_gpt.py --steps 300`，本机实测总耗时 42 s（训练 35 s），第 300 步 val loss 2.234。

**预计用时：** 全篇约 10 小时（阅读 4 + 动手 6）；两周核心路线只读其中一部分，见 [00 篇路线图](00-overview.md)。

**前置：** [线性代数速回](01-linear-algebra-refresher.md)（矩阵乘法、shape 规则）和[机器学习基础](01a-ml-basics.md)（参数、损失、梯度下降）。本篇只讲"前向计算算什么"；损失和优化器的细节在[第 03 篇](03-training.md)。

讲解顺序参考了 Karpathy 的 [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) 和 [nanoGPT](https://github.com/karpathy/nanoGPT)：先数据和分词，再一个最小可训练模型，再逐层加注意力、多头、MLP、残差、归一化。不同之处是本篇直接写 2026 年开源模型的主线结构（RMSNorm + pre-norm + SwiGLU），不先写 GPT-2 的 LayerNorm + GELU 再改。

完整代码：[llm-fundamentals/code/02_gpt.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/02_gpt.py)，数据 `code/data/tinyshakespeare.txt`（莎士比亚作品选，约 1.1 MB，来自 [karpathy/char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)）。

## 1. 整体：模型就是一个函数

语言模型（Language Model）做的事情只有一件：给定前面的 token 序列，输出下一个 token 在整个词表上的概率分布。生成文本就是反复"算分布 → 抽一个 token → 接到末尾"。

一次前向计算的输入和输出：

- 输入 `idx`：整数张量，shape `[B, T]`。B 是批大小（batch size），T 是序列长度。
- 输出 `logits`：浮点张量，shape `[B, T, V]`。V 是词表大小（vocabulary size）。`logits[b, t, :]` 经过 softmax 就是"看到第 0..t 个 token 后，第 t+1 个 token 的分布"。

所以一条长度 T 的序列一次给出 T 个预测，T 个位置同时训练。这是 GPT 训练效率高的直接原因。

中间是 L 个结构完全相同的 Transformer 块（block）叠起来。

**符号**：本系列统一用 D 表示模型宽度、ff 表示 FFN 中间维度、$d_h$ 表示每头维度、H 表示头数、V 表示词表大小。正文和公式一律用这套符号；代码沿用 nanoGPT 习惯，变量名映射为：`d_model`/`d` = D，`hidden`/`h` = ff，`heads`/`H` = H，`hd` = $d_h$，`self.tok` = 词嵌入矩阵 $W_{\text{emb}}$（字母 E 在本系列留给专家数）。矩阵一律按行向量写：$y = xW$，$W$ 的 shape 是 `[in, out]`。下面的交互图给出整条路径和每一步的 shape，可以切换到真实模型的配置看数字。

<div class="viz" id="viz-02-block"></div>
<script src="/llm-fundamentals/assets/02-block-diagram.js"></script>

试一试：切到 Qwen3-8B 配置，先用第 8 节的 $3D\cdot ff$ 预测每层 MLP 参数（$3\times4096\times12288\approx1.51$ 亿），再看图核对。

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

字符级只适合教学。生产模型用**字节级 BPE（Byte-level Byte Pair Encoding，字节对编码）**。下面先讲它怎么训练、怎么编码，再讲词表大小怎么选，最后讲聊天模板和特殊 token——这部分是推理服务里最常见的线上 bug 来源之一。

### 2.1 BPE：训练与编码

**训练**（离线做一次，得到一张有序的合并表 merges）：

1. 预切分（pre-tokenization）：先用正则把文本切成"词块"，例如 `" the"`、`","`、`"\n\n"`。合并永远不跨词块，避免产生"单词尾 + 标点 + 下一个词头"这种无意义的 token。GPT-2/Llama-3/Qwen 都有各自的正则。
2. 把每个词块转成 UTF-8 字节序列，初始词表就是 256 个字节。
3. 统计所有词块内相邻 token 对的出现次数（按词块频率加权），把最多的一对合并成一个新 id，记入 merges（记录顺序就是优先级 rank）。
4. 重复第 3 步，直到词表达到目标大小 V。

**编码**（推理时每个请求都做）：对每个词块，从字节序列出发，反复找出"在 merges 里 rank 最小"的相邻对并合并，直到没有可合并的对。**解码**就是把每个 id 对应的字节串拼起来，再按 UTF-8 解码。

完整实现 120 行左右：[02_bpe.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/02_bpe.py)。核心是编码函数：

```python
def encode_chunk(b, merges):            # b: 一个词块的 UTF-8 字节串；merges: {(a, b): new_id}
    ids = list(b)                       # 初始：每个字节一个 id（0..255）
    while len(ids) >= 2:
        pair = min(zip(ids, ids[1:]), key=lambda p: merges.get(p, 1 << 30))  # rank 最小的一对
        if pair not in merges:
            break
        j, out, i = merges[pair], [], 0
        while i < len(ids):             # 把所有该对替换成新 id
            if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                out.append(j); i += 2
            else:
                out.append(ids[i]); i += 1
        ids = out
    return ids
```

在 tiny Shakespeare 训练集（1,003,854 字节）上训练到 2048，再在验证集（111,540 字节）上编码。本机真实输出（`python 02_bpe.py`，约 45 s）：

```
     V  val token 数   字节/token        嵌入+输出头参数(D=192)
   256      111,540       1.00                 98,304
   512       58,664       1.90                196,608
  1024       48,838       2.28                393,216
  2048       42,989       2.59                786,432
前 10 次合并: [' t', 'he', ' a', 'ou', ' s', ' m', 'in', ' w', 're', 'ha']
最后 5 个 token: ['ier', 'os', ' nothing', 'ork', 'ichard']
encode('To be, or not to be') -> 7 个 token [395, 305, 44, 528, 321, 288, 305]；decode 还原一致: True
encode('大模型 🚀 naïve') -> 19 个 token [229, 164, 167, 230, 168, 161, 229, 158, 139, 32, 240, 159]…；decode 还原一致: True
整份验证集 round-trip 一致: True
```

- 前几次合并是英文里最常见的字母对（`" t"`、`"he"`），越往后越像完整的词（`" nothing"`）。
- **字节回退（byte fallback）**：训练语料里没有中文和 emoji，但它们照样能编码——落回原始字节，每个汉字 3 个 token、🚀 4 个。字节级 BPE 没有"未知 token"。代价是语料里少见的语言 token 数多、上下文"变短"、推理变贵。这就是多语言模型要在分词器训练数据里放足各语言的原因。
- **round-trip**（`decode(encode(s)) == s`）必须对任意输入成立。分词器升级、改正则、加特殊 token 后，第一件事就是跑 round-trip 测试。

### 2.2 词表大小 V 的取舍

V 变大，同样文本的 token 数变少（上表 256→2048 时每 token 字节从 1.00 升到 2.59，序列短了 61%）。序列短意味着：注意力的 $2T^2 D$ FLOPs、KV 缓存（每 token 一份）、生成同样文字需要的 decode 步数都变小。代价是词嵌入和输出头的参数 $2VD$（不共享时）线性变大；输出头的 FLOPs 是每 token $2DV$，softmax 也要在 V 个数上做。词表越大，越多 token 在训练语料里出现得少，这些行的嵌入学不好。

真实模型（数字来自各自 `config.json` / `tokenizer_config.json`）：

| 模型 | 词表大小 V | D | 嵌入+输出头参数 $2VD$ | 来源 |
|---|---|---|---|---|
| DeepSeek-V4-Flash | 129,280（约 128K） | 4096 | 10.6 亿 | [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json) 的 `vocab_size`；[技术报告](https://arxiv.org/abs/2606.19348) 4.1 节 |
| Qwen3-8B | 151,936（含填充；实际 token 151,669，最后一个特殊 token id 151668） | 4096 | 12.4 亿（占 8.19B 的 15%） | [config.json](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)、[tokenizer_config.json](https://huggingface.co/Qwen/Qwen3-8B/blob/main/tokenizer_config.json) |
| Llama-3.1-8B（小型参照） | 128,256 | 4096 | 10.5 亿（占 8.03B 的 13%） | [config.json](https://huggingface.co/unsloth/Meta-Llama-3.1-8B/blob/main/config.json) |

`vocab_size` 常被填充到 64 或 128 的倍数（151,936 = 128 × 1187），让输出头的矩阵乘形状对 GPU 友好，并方便张量并行时按 V 均分；多出来的行永远不会被采样到。对 8B 模型，10–12 亿嵌入参数是可以接受的；对小模型，同样的词表占比大得多：Qwen3-0.6B 的 D=1024，一份 $VD$ 就是 1.56 亿参数，所以它的 config 里 `tie_word_embeddings: true`，嵌入和输出头共用一个矩阵。

### 2.3 特殊 token 与聊天模板

对话模型的输入不是裸文本，而是按**聊天模板（chat template）**拼成的一条序列，模板里有若干**特殊 token（special tokens）**标记角色边界。Qwen3 用 ChatML 格式（`tokenizer_config.json` 里的 Jinja 模板）：

```
<|im_start|>user
Who art thou?<|im_end|>
<|im_start|>assistant
A poor player.<|im_end|>
```

其中 `<|im_start|>`、`<|im_end|>`、`<|endoftext|>` 在 Qwen3 词表里是单个 id：151644、151645、151643。Llama-3.1 用另一套：`<|begin_of_text|>`=128000、`<|start_header_id|>`=128006、`<|end_header_id|>`=128007、`<|eot_id|>`=128009。推理引擎靠"生成了结束 token（如 `<|im_end|>`/`<|eot_id|>`）"判断一轮回答结束。

特殊 token 必须在 BPE 之前**整体切出来**，不能当普通文本编码。02_bpe.py 的演示（给本词表加两个特殊 id 1024、1025）：

```
  特殊 token 整体切分: 23 个 token，含 id 1024 的次数 2
  当普通文本编码     : 49 个 token，含 id 1024 的次数 0；'<|im_start|>' 被拆成 8 个普通 token
  训练时 assistant 回答前的前缀 15 个 token；推理漏加 generation prompt 后 10 个——模型要先自己猜 'assistant\n'
```

**生产里常见的分词 bug**：

- **训练/推理模板不一致**：SFT 时用了一种模板（或某个版本的模板），服务端 `apply_chat_template` 用了另一种；或推理时没加 `add_generation_prompt=True`（末尾的 `<|im_start|>assistant\n`）。模型看到的 token 序列是训练时从没见过的分布，表现为答非所问、续写用户的话、不停止。
- **特殊 token 被当文本编码**：上面的第二行。用户输入里如果出现字面量 `<|im_end|>`，反过来也有问题：分词器若把它识别成特殊 token，用户就能伪造角色边界（提示词注入），所以服务端对用户文本应关闭特殊 token 解析。
- **停止条件**：只认 `<|endoftext|>` 不认 `<|im_end|>`（或反过来），模型生成完一轮后继续往下编下一轮对话。
- **BOS 重复**：模板里已经写了 `<|begin_of_text|>`，分词器又自动加一次（`add_bos_token`），序列开头出现两个 BOS。
- **round-trip 与流式解码**：一个汉字的 3 个字节可能分在两个 token 里，流式输出时逐 token 解码会出现半个字符（`errors="replace"` 显示成 �），要等字节凑齐再吐给用户。
- **训练数据和分词器版本绑定**：预训练数据通常是离线分好词的 token 文件；换分词器必须重新分词，否则 id 全错但不报错。

后训练里模板的作用见[第 15 篇](15-post-training-rl.md)。本篇其余部分继续用字符级分词，V = 65。

## 3. 嵌入：整数变向量

整数 id 本身没有"大小"意义（id 5 不比 id 3 "大"），要先查表变成向量。

**词嵌入（token embedding）**是一个可学习的矩阵 $W_{\text{emb}}$，shape `[V, D]`。D 是模型宽度（hidden size / d_model）。第 i 行就是 id 为 i 的 token 的向量。查表 `W_emb[idx]` 等价于用 one-hot 向量（V 维、只有第 i 位是 1、其余全是 0）乘 $W_{\text{emb}}$，但实现上就是取行。

**位置嵌入（position embedding）**：注意力本身不区分顺序（后面会看到，它只算两两点积），所以要把"第几个位置"的信息加进去。本篇用最简单的可学习绝对位置嵌入，矩阵 $P$ 的 shape `[T_max, D]`：

```python
x = self.tok(idx) + self.pos(torch.arange(T))   # [B, T, d] + [T, d] -> [B, T, d]（广播）
```

生产模型（Qwen3、Llama-3、DeepSeek-V4）不用这种加法式位置嵌入，而是在注意力里对 q、k 做旋转位置编码（Rotary Position Embedding，RoPE），没有位置参数，并能外推到更长上下文。原理在[第 10 篇](10-positional-encoding-long-context.md)。本篇选绝对位置嵌入只是为了让代码短；它不影响后面所有模块。

从这里开始，每个位置都是一个 D 维向量。整个模型的主干就是一条 shape 始终为 `[B, T, D]` 的数据通路，叫**残差流（residual stream）**。每个 block 读它、算点东西、再加回去。

### 3.1 最小基线：bigram 模型

在加任何 Transformer 零件之前，先训练一个最小模型当基线：只有词嵌入和输出头，每个位置只看自己这个字符猜下一个字符（bigram，二元模型）。后面每加一个零件，都和它比 loss。

```python
class Bigram(nn.Module):
    def __init__(self, V, D):
        super().__init__()
        self.tok = nn.Embedding(V, D)                  # [V, D]
        self.head = nn.Linear(D, V, bias=False)        # [D, V]
    def forward(self, idx, y):                         # idx, y: [B, T]
        logits = self.head(self.tok(idx))              # [B, T, V]，位置之间没有任何交流
        return F.cross_entropy(logits.view(-1, V), y.view(-1))
```

它能学到的上限就是"给定当前字符，下一个字符的条件分布"。脚本 [02_ablation.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/02_ablation.py) 用和 02_gpt.py 相同的数据、批大小（B=32，T=128）、优化器和学习率调度，先把 bigram 训到收敛（2000 步），再在相同 300 步预算下逐个加零件（D=192，4 层，6 头；val 取 50 个批的平均）。本机 MPS 真实输出（总耗时约 3.5 分钟）：

```
device=mps V=65  ln(V)=4.174
bigram    	 参数    25,152  步数  2000  val 2.490    10.2s
bigram    	 参数    25,152  步数   300  val 2.817     1.5s
+attn     	 参数   641,088  步数   300  val 2.428    23.9s
+attn+mlp 	 参数 1,820,736  步数   300  val 2.232    42.5s
完整-残差     	 参数 1,820,736  步数   300  val 3.345    42.0s
完整-norm   	 参数 1,820,736  步数   300  val 2.668    26.3s
```

（bigram 的 25,152 = $2 \times 65 \times 192$ 加一个未使用的 192 维最终 norm 权重。）

| 配置（300 步） | val | 相对上一行 |
|---|---|---|
| bigram（收敛，2000 步） | 2.490 | 基线上限 |
| + 位置嵌入 + 4 层注意力（带残差和 RMSNorm，无 MLP） | 2.428 | 比收敛的 bigram 低 0.06，比同 300 步的 bigram（2.817）低 0.39 |
| + SwiGLU MLP（= 完整模型） | 2.232 | −0.20 |
| 完整模型去掉残差 | 3.345 | +1.11，比 bigram 还差 |
| 完整模型去掉全部 RMSNorm | 2.668 | +0.44 |

怎么读：

- bigram 收敛在 2.49：只看一个字符，下一个字符的不确定性大约相当于在 $e^{2.49}\approx 12$ 个字符里猜。要再往下降，必须看更多上文——这正是注意力的作用。完整模型训满 2000 步到 1.49（见第 9 节）。
- 只有 300 步时，注意力层已经超过了收敛的 bigram；加上 MLP 再降 0.2。
- 去掉残差后 4 层网络在 300 步里几乎学不动（3.345，接近只按字符频率猜的 3.31，见练习 2）；去掉归一化损失也很大。这两项不加任何参数，却决定了能不能训起来。
- 单个种子、300 步，0.05 以内的差别不要当结论。

## 4. 自注意力：位置之间交换信息

到目前为止，每个位置的向量只知道自己是哪个 token。要预测下一个 token，位置 t 必须读到前面位置的信息。**自注意力（self-attention）**就是做这件事的模块：每个位置输出前面所有位置的向量的加权平均，权重由内容决定。

### 4.1 一步一步算（单头）

记一个 block 的输入为 $X$，shape `[T, D]`（先忽略 batch）。

**① 三个投影。** 用三个可学习矩阵 $W_Q, W_K, W_V$（shape 都是 `[D, D]`）得到：

$$Q = XW_Q,\quad K = XW_K,\quad V = XW_V$$

$Q, K, V$ 的 shape 都是 `[T, D]`。第 i 行 $q_i$ 叫查询（query），表示"位置 i 想找什么"；$k_j$ 叫键（key），表示"位置 j 能提供什么"；$v_j$ 叫值（value），是位置 j 真正被读走的内容。三者从同一个 $X$ 线性变换得到，区别只在各自的矩阵是分开学习的。

**② 打分。** 每对位置的匹配程度用点积衡量：

$$S = QK^\top$$

$S$ 的 shape 是 `[T, T]`，$S_{ij} = q_i \cdot k_j$。这一步是 `[T, D] @ [D, T]` 的矩阵乘，计算量 $2T^2 D$ FLOPs（每次乘加算 2 次浮点运算，与[第 01 篇](01-linear-algebra-refresher.md)的 $2mnk$ 约定一致）；第 ⑥ 步 $AV$ 同样是 $2T^2 D$。这就是"注意力随序列长度平方增长"的来源。

**③ 缩放。** 除以 $\sqrt{d_h}$（$d_h$ 是每个头的维度，单头时等于 D）。原因见 4.2。

**④ 因果掩码（causal mask）。** 位置 i 预测的是第 i+1 个 token，它不能看到 i 之后的位置，否则训练时等于直接看答案。做法是把 $j > i$ 的分数设为 $-\infty$：

$$S'_{ij} = \begin{cases} S_{ij}/\sqrt{d_h} & j \le i \\ -\infty & j > i \end{cases}$$

**⑤ softmax。** 每一行做 softmax，变成非负且和为 1 的权重 $A$（shape `[T, T]`）：

$$A_{ij} = \frac{e^{S'_{ij}}}{\sum_{j'} e^{S'_{ij'}}}$$

$e^{-\infty}=0$，所以被掩掉的位置权重恰好为 0。

**⑥ 加权求和。**

$$O = AV$$

$O$ 的 shape `[T, D]`。$o_i = \sum_{j \le i} A_{ij} v_j$，就是前 i+1 个位置的 v 的加权平均。

下面的交互图用 5 个 token、D=4 的小例子把这六步的每个矩阵都画出来。可以取消"除以 √d"，对比第 ⑤ 步的权重分布。

<div class="viz" id="viz-02-attn"></div>
<script src="/llm-fundamentals/assets/02-attention-stepper.js"></script>

试一试：走到第 ⑤ 步，取消"除以 √d"，先预测每行权重会更集中（最大值变大）还是更平均，再看图核对。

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

PyTorch 提供同样语义的 `torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)`（[文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)），在 GPU 上会分派到 FlashAttention 等融合 kernel。脚本启动时用随机输入对比两者，本机 MPS 上的真实输出：

```
手写注意力 vs F.scaled_dot_product_attention: max|diff| = 2.38e-07
```

差异在 float32 舍入误差量级，说明手写版本语义正确。生产中始终用融合 kernel，因为手写版会把 `[B, H, T, T]` 的分数矩阵完整写进显存；[第 06 篇](06-flashattention.md)讲怎么避免。

### 4.2 为什么除以 √d

假设 q、k 的每个分量独立、均值 0、方差 1。点积 $q\cdot k = \sum_{m=1}^{d_h} q_m k_m$ 是 $d_h$ 个方差为 1 的项之和，方差为 $d_h$，标准差 $\sqrt{d_h}$。$d_h=128$ 时，分数的典型幅度约 11；softmax 对 11 和 0 的输出比是 $e^{11}\approx 6\times10^4$，几乎是 one-hot。这时 softmax 的梯度接近 0，模型学不动。除以 $\sqrt{d_h}$ 把分数的方差拉回 1。这是 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) 3.2.1 节给出的理由。

在我们的小模型里（$d_h=32$，初始化标准差 0.02），初始分数本来就很小，去掉缩放在短训练中不一定变差——见练习 3 的真实结果。头维度越大、训练越长，缩放越重要。2026 年的模型还会在 q、k 上再加一层 RMSNorm（QK-Norm）进一步限制分数大小：DeepSeek-V4 报告写明对每个头的 query 和压缩后的 KV 条目做 RMSNorm，"avoids exploding attention logits"。

### 4.3 多头注意力：拆头和合头

单头注意力每个位置只能得到一组权重。**多头注意力（Multi-Head Attention，MHA）**把 D 维切成 H 份，每份 $d_h = D/H$ 维独立做一次注意力，再拼回来。不同的头可以关注不同的东西（比如一个头看前一个字符，另一个头看同一个单词的开头）。

参数量不变（还是三个 `[D, D]` 矩阵），只是 reshape：

```python
q, k, v = self.qkv(x).split(d, dim=-1)                    # 各 [B, T, d]
q, k, v = (t.view(B, T, H, hd).transpose(1, 2)             # 拆头 -> [B, H, T, hd]
           for t in (q, k, v))
o = attention_by_hand(q, k, v)                              # [B, H, T, hd]
o = o.transpose(1, 2).contiguous().view(B, T, d)            # 合头 -> [B, T, d]
return self.proj(o)                                         # 输出投影 W_O: [d, d]
```

H 维放在 T 之前，是为了让矩阵乘法把 B 和 H 都当作批维度：`[B, H, T, hd] @ [B, H, hd, T] -> [B, H, T, T]`。合头之后的输出投影 $W_O$（`[D, D]`）把各头的结果混合。所以每层注意力共 $4D^2$ 个参数（不带偏置）。

**生产中的差别：** 2026 年的模型几乎不用"K、V 头数 = Q 头数"的原始 MHA。Qwen3-8B 和 Llama-3.1-8B 的 config 都是 32 个 Q 头、8 个 KV 头（`num_key_value_heads: 8`），即分组查询注意力（Grouped-Query Attention，GQA），4 个 Q 头共享一组 K/V，K/V 投影各只有 $D \times 8 d_h$。DeepSeek 系列用 MLA（低秩压缩 KV）、V4 又在其上做压缩与稀疏（CSA/HCA）。动机都是推理时 KV 缓存太大，见[第 11 篇](11-kv-compression.md)和[第 12 篇](12-sparse-attention.md)。本篇的 MHA 是这些变体的共同基础：它们只改"K、V 从哪来、存多少"，第 ②–⑥ 步不变。

## 5. MLP：每个位置独立做非线性变换

注意力在位置之间搬运信息，但它对 V 只做加权平均（线性）。每个 block 还有一个**前馈网络（Feed-Forward Network，FFN，也常叫 MLP）**，对每个位置独立做一次非线性变换。模型的大部分参数在这里。

GPT-2 时代的 FFN 是"升维 → GELU → 降维"。2026 年主流（Qwen3、Llama-3、DeepSeek-V4 的每个专家）用 **SwiGLU**（[Shazeer 2020, GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)）：

$$\text{FFN}(x) = W_{\text{down}}\big(\text{SiLU}(xW_{\text{gate}}) \odot xW_{\text{up}}\big)$$

- $x$：`[T, D]`；$W_{\text{gate}}, W_{\text{up}}$：`[D, ff]`；$W_{\text{down}}$：`[ff, D]`。ff 是中间维度（`intermediate_size`）。
- $\text{SiLU}(z) = z\cdot\sigma(z)$，$\sigma$ 是 sigmoid。$\odot$ 是逐元素乘。
- 一支算"门"，另一支算"值"，门控制每个中间通道放多少过去。论文在相同参数量下比较，GLU 类变体的困惑度（perplexity，$e^{\text{loss}}$，越低越好，定义见[第 03 篇](03-training.md)）比 ReLU/GELU 低。

三个矩阵共 $3D\cdot ff$ 个参数。为了和"$ff=4D$ 的两矩阵 FFN"（$8D^2$）参数量相当，常取 $ff\approx\frac{8}{3}D$。我们的代码取 $D=192$，$ff=512$。真实模型不严格遵守：Qwen3-8B 是 $D=4096$、$ff=12288$（3 倍），Llama-3.1-8B 是 $ff=14336$（3.5 倍）。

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

为什么：反向传播时，$x + f(x)$ 对 $x$ 的梯度是 $I + \partial f/\partial x$。那个 $I$ 让梯度可以不经任何子层直接从最后一层流回第一层。没有残差，梯度要连续乘几十个雅可比矩阵（Jacobian，每个子层输出对输入的偏导数矩阵，shape `[D, D]`），很容易衰减到 0 或爆炸，深层网络就训不动（[He et al. 2015](https://arxiv.org/abs/1512.03385)）。练习 2 会看到，即使只有 4 层，去掉残差后 loss 也慢得多。

DeepSeek-V4 把普通残差换成了 mHC（Manifold-Constrained Hyper-Connections）：把残差流加宽成几路、层间用受约束的小矩阵混合，细节见其[技术报告](https://arxiv.org/abs/2606.19348) 2.2 节。本篇只实现普通残差。

### 6.2 归一化：RMSNorm 与 pre-norm

残差流一层层累加，数值幅度会漂移。归一化把每个位置的向量缩放到稳定的尺度后再送进子层。

**LayerNorm**（GPT-2 使用）：减均值、除标准差、再乘可学习的 $\gamma$ 加 $\beta$。
**RMSNorm**（[Zhang & Sennrich 2019](https://arxiv.org/abs/1910.07467)，Qwen3、Llama-3、DeepSeek-V4 使用）：不减均值，只除以均方根：

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{D}\sum_{m=1}^{D} x_m^2 + \epsilon}} \odot \gamma$$

$x$ 是一个位置的 D 维向量，$\gamma$ 是 D 维可学习缩放，$\epsilon$ 防止除零（Qwen3 取 1e-6）。论文的论点是 LayerNorm 的"减均值"对效果不必要，去掉后少一次归约，更快。每个 RMSNorm 只有 D 个参数。

```python
def forward(self, x):                            # x: [B, T, d]
    rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()   # [B, T, 1]
    return x * rms * self.weight
```

**pre-norm**：归一化放在子层之前（`x + f(norm(x))`），而不是原始 Transformer 的 post-norm（`norm(x + f(x))`）。pre-norm 下残差通路上没有任何归一化，就是一条纯加法链，梯度直通，深层训练更稳；代价是残差流幅度随层数增长，所以最后输出头前要再加一个最终归一化（代码里的 `norm_f`）。

## 7. 输出头与 logits

最后一层之后做一次 RMSNorm，再乘输出矩阵 $W_{\text{head}}$（`[D, V]`）：

$$\text{logits} = \text{RMSNorm}(x_L)\,W_{\text{head}}$$

$x_L$ 是最后一层输出，shape `[B, T, D]`；logits 的 shape 是 `[B, T, V]`。

logits 是未归一化的分数，softmax 后是下一个 token 的概率。训练时用交叉熵损失（cross-entropy）比较 logits 和真实下一个 token（[第 03 篇](03-training.md)详讲）。生成时取最后一个位置的 logits，除以温度（temperature）后采样：

```python
logits, _ = self(idx[:, -T_max:])
probs = (logits[:, -1, :] / temperature).softmax(-1)      # [B, V]
idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
```

这个循环每生成一个 token 都重算整个前缀，非常浪费。[第 04 篇](04-inference-kv-cache.md)用 KV 缓存解决。

有的模型让 $W_{\text{head}}$ 与词嵌入 $W_{\text{emb}}$ 共用（`tie_word_embeddings: true`）。Qwen3-8B 和 Llama-3.1-8B 的 config 都是 `false`，本篇代码也不共享。

## 8. 参数量：公式、代码、真实模型

把上面每一块加起来（不带偏置，记 L 为层数）：

$$N = \underbrace{VD}_{\text{词嵌入}} + \underbrace{T_{\max}D}_{\text{位置}} + L\big(\underbrace{4D^2}_{\text{注意力}} + \underbrace{3D\cdot ff}_{\text{SwiGLU}} + \underbrace{2D}_{\text{两个 RMSNorm}}\big) + \underbrace{D}_{\text{最终 norm}} + \underbrace{DV}_{\text{输出头}}$$

本篇配置 $V=65$、$T_{\max}=128$、$D=192$、$L=4$、$ff=512$，脚本输出：

```
d=192 heads=6 layers=4 hidden=512  参数量 公式=1,820,736  代码=1,820,736
```

注意头数 H 不出现在公式里：拆头只是 reshape。

换成 GQA 后注意力项变成 $2D^2 + 2D\cdot H_{kv} d_h$（Q 和 O 是 `[D,D]`，K、V 是 `[D, H_kv·d_h]`），去掉位置项。用 config 里的数代入：

| 模型 | V | D | L | ff | $H_{kv}\times d_h$ | 公式结果 |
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

命令：`python 02_gpt.py`（默认 2000 步，B=32，T=128，Apple Silicon，MPS；约 5 分钟。先跑 `--steps 300` 试通流程，本机 42 s，第 300 步 val 2.234）。完整输出：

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
- 最终验证集 loss 约 1.5（最低 1.486）。nanoGPT README 中 A100 上 6 层、D=384、T=256 的配置最好验证 loss 是 1.4697；我们的模型小一个量级、训练 5 分钟，差距合理。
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
<li><strong>数值</strong>：权重 BF16 存储、训练用混合精度（第 03 篇）；注意力用 FlashAttention 类融合 kernel，不物化 <code>[T, T]</code> 分数矩阵（第 06 篇）；q/k 加 RMSNorm 防止注意力分数爆炸。</li>
<li><strong>训练</strong>：数据按文档打包成定长序列；DeepSeek-V4 预训练用样本级注意力掩码（sample-level attention masking），即一个序列里不同文档之间互相看不见，比本篇的纯因果掩码多一层限制。</li>
</ul></div>

## 读论文时怎么定位

一篇改 Transformer 结构的论文，先问它改的是哪一个零件：

- **注意力的打分/掩码/KV 来源**（GQA、MLA、稀疏、线性注意力）：主要 tradeoff 是质量 vs KV 缓存大小与长序列计算量。看它在长上下文评测（如 RULER，在长文本里检索/追踪信息的合成评测）和解码吞吐上的数字，以及是否已在 DeepSeek/Qwen/Kimi 的发布模型中使用。
- **FFN**（激活函数、MoE、专家粒度）：tradeoff 是每 token 计算量 vs 总参数量与通信。DeepSeek-V4 报告第 3 节甚至提议把 SwiGLU 换成不含指数和除法的逐元素激活，理由是减少矩阵乘（General Matrix Multiply，GEMM）之后的逐元素处理开销——这个改动出于硬件效率，与模型质量无关。
- **残差/归一化**（mHC、QK-Norm、归一化位置）：tradeoff 是训练稳定性 vs 额外计算和实现复杂度。这类改动往往只在大规模、深层时才显出差别，小模型实验的结论要打折扣。
- **离生产多远**：在 ≥ 数十亿参数、≥ 万亿 token 上验证过、并被至少一个主流开源模型采用的，可以认为接近生产；只在 GPT-2 small 规模上报告困惑度的，先当作假设。

## 动手练习

每个练习用 `--steps 400` 跑（本机每次约 1 分钟，D=512 的配置约 2.3 分钟），和同步数的基线比较。下面是本机真实结果（第 400 步，val 为 20 个批的平均）：

| 命令 | 参数量 | train | val |
|---|---|---|---|
| `python 02_gpt.py --steps 400`（基线，6 头） | 1,820,736 | 2.008 | 2.077 |
| `--heads 1` | 1,820,736 | 1.764 | 1.906 |
| `--heads 12` | 1,820,736 | 2.042 | 2.103 |
| `--no-residual` | 1,820,736 | 3.313 | 3.342 |
| `--no-scale` | 1,820,736 | 1.716 | 1.862 |
| `--mlp gelu` | 1,820,736 | 2.151 | 2.188 |
| `--d_model 512 --heads 2` | 12,981,760 | 1.501 | 1.689 |
| `--d_model 512 --heads 2 --no-scale` | 12,981,760 | 2.434 | 2.464 |

注意 `--steps 400` 时学习率在 400 步内衰减完，所以基线数字和 2000 步完整运行的第 400 步不同。只有一次种子，差距 0.1 以内的结论不可靠。

**练习 1：改头数。** `--heads 1`、`--heads 12`。**预期：**参数量打印完全不变（1,820,736，验证 H 不进公式）；val 分别为 1.906、2.103（±0.03）。再换 `--seed 1` 比较 6 头和 1 头。

<details markdown="1"><summary>参考解答</summary>

`--seed 1` 的真实结果：6 头 val 2.064，1 头 val 1.873——换种子后 1 头仍然更好，结论稳定。 在这个规模（D=192、T=128、400 步）下，多头的好处被每头维度变小（6 头时 $d_h=32$）抵消；字符级任务需要的"查找模式"很少，几个头就够。这个结论不能外推到大模型：Qwen3-8B 用 32 个 Q 头，每头仍有 $d_h=128$。

</details>

**练习 2：去掉残差。** `--no-residual`。**预期：**val 3.342（±0.03），而基线 2.077。和"只按字符出现频率猜"的损失（tiny Shakespeare 的单字符熵，实测 3.313）几乎相同，也就是 4 层网络基本没学到上下文——比 3.1 节收敛的 bigram（2.49）还差。

<details markdown="1"><summary>参考解答</summary>

没有残差时，词嵌入的信息必须穿过 8 个子层（4 层 × 注意力+MLP）才能到输出头，每个子层在初始化时都把信号乘上一个标准差 0.02 的随机矩阵，信号和梯度都在逐层衰减（6.1 节的雅可比连乘）。模型只能先学到与输入无关的偏置，也就是字符频率分布，loss 停在单字符熵 3.31 附近。3.1 节的消融里同样的现象出现在 300 步：3.345。

</details>

**练习 3：去掉 √d 缩放。** `--no-scale`。真实结果：短训练里没有变差（val 1.862 vs 2.077）。原因：$d_h=32$、权重初始化标准差 0.02，初始分数远小于 1，softmax 本来就不饱和。改 `--d_model 512 --heads 2`（$d_h=256$）再比较有无 `--no-scale`。**预期：**有缩放 val 1.689，去掉缩放 2.464（±0.05），差距 0.78，远大于种子噪声。

<details markdown="1"><summary>参考解答</summary>

$d_h=256$ 时，不缩放的分数是缩放后的 $\sqrt{256}=16$ 倍（$d_h=32$ 时只是 5.7 倍），q、k 一旦在训练中长出 O(1) 的幅度，softmax 就饱和成接近 one-hot，梯度变小，400 步里学得明显慢。要直接看饱和：在 `attention_by_hand` 的 `w = scores.softmax(dim=-1)` 下一行临时加 `print(w.max(-1).values.mean().item())`（加一个计数器只打印前几次），对比有无 `--no-scale`。这说明 4.2 节的理由在头维度大时才显现；主流模型的 $d_h$ 多为 128（Qwen3-8B、Llama-3.1-8B），缩放不可省。

</details>

**练习 4：BPE 词表大小。** 运行 `python 02_bpe.py`，再把训练目标改成 4096（`train_bpe(train_text, 4096)`，循环里加上 4096）。现在脚本支持 `python 02_bpe.py --sizes 256,512,1024,2048,4096`（本机约 80 s）。预期每 token 字节为 1.00/1.90/2.28/2.59/2.94（确定性算法，应逐位一致）。算一下：对 D=4096 的模型，V 从 2048 加到 4096 多出多少嵌入+输出头参数（$2\times2048\times4096\approx1680$ 万）。

<details markdown="1"><summary>参考解答</summary>

真实输出的 4096 行：`4096       37,984       2.94              1,572,864`。V 每翻一倍，每 token 字节数的增量是 0.90、0.38、0.31、0.35：第一次翻倍收益最大，之后每翻一倍只多约 0.3–0.4 字节/token（序列缩短约 12%），而嵌入参数每次都翻倍。这就是对数式的收益对线性的代价。生产词表停在 128K–152K，是在多语言覆盖、序列长度和嵌入参数之间折中的结果。

</details>

KV 缓存留到[第 04 篇](04-inference-kv-cache.md)的练习。

## 自检：你现在应该能

- 不看代码写出一个 block 里每个张量的 shape（`[B,T,D]` → `[B,H,T,d_h]` → `[B,H,T,T]` → `[B,T,D]`），并说出 $QK^\top$ 是 $2T^2 D$ FLOPs。
- 用第 8 节公式算出 Llama-3.1-8B 的参数量 8,030,261,248，并说出嵌入+输出头占 13%。
- 手工对一个短字节串执行 BPE 编码（按 rank 重放合并），说出 V 从 256 增到 2048 时 tiny Shakespeare 每 token 字节数从 1.00 变到 2.59、嵌入参数翻 8 倍。
- 列出至少 3 种聊天模板/特殊 token 的线上 bug，并说出怎么用 round-trip 测试和 token 级对比来排查。
- 说出最小基线（bigram，收敛 val 2.49）之上注意力、MLP、残差、归一化各自的作用，以及去掉残差为什么会比 bigram 还差。

## 延伸阅读

- Karpathy，[Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)（视频）与 [nanoGPT](https://github.com/karpathy/nanoGPT)：本篇的讲解顺序和数据集来源。README 写明 nanoGPT 已不再维护，后续项目是 [nanochat](https://github.com/karpathy/nanochat)。
- Vaswani et al.，[Attention Is All You Need](https://arxiv.org/abs/1706.03762)（2017）：缩放点积注意力与多头注意力原文。
- Shazeer，[GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)（2020）：SwiGLU。
- Zhang & Sennrich，[Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)（2019）：RMSNorm。
- He et al.，[Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)（2015）：残差连接。
- DeepSeek-AI，[DeepSeek-V4 技术报告](https://arxiv.org/abs/2606.19348)（2026）：2.2 节 mHC、第 2 章 q/KV RMSNorm 与部分 RoPE、4.2.1 节模型配置。
- PyTorch，[scaled_dot_product_attention 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)。
- Karpathy，[minbpe](https://github.com/karpathy/minbpe)：最小 BPE 分词器实现。
