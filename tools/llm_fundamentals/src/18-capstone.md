---
title: 综合项目：把玩具 GPT 变成一个小推理引擎
desc: 用第 02 篇的 GPT 从零搭一个带 KV 缓存、GQA、分页 KV、连续批处理、chunked prefill 和前缀缓存的推理引擎，每一步都有验收测试和本机实测数字；最后用 roofline 估 Qwen3-8B 在 H100 上的速度，并按第 14 篇的清单评估一篇新论文。
date: 2026/12/26
---

## 这一篇解决什么问题

前面各篇分别讲了 KV 缓存（[04](04-inference-kv-cache.md)）、带宽模型（[05](05-gpu-performance-model.md)）、PagedAttention 与调度（[07](07-serving-systems.md)）、GQA（[11](11-kv-compression.md)）、读论文（[14](14-reading-papers.md)）。这一篇把它们拼成一个能跑的东西：一个约 400 行的单进程推理引擎，结构和 vLLM V1 一一对应。

**读完能做什么：**

- 自己写出并验证：KV 缓存 decode、GQA、块大小 16 的块表、带 token 预算的连续批处理、chunked prefill、按块哈希的前缀缓存。
- 对每个组件说出它在 vLLM 里对应哪个类、改了它会影响哪个指标（吞吐、TTFT、ITL、显存）。
- 不跑 GPU，估出一个 8B 稠密模型在 H100 上单请求 decode 的上限，并解释和实测差在哪。
- 用一页纸评估一篇新的推理论文。

**预计用时：** 全篇约 8 小时（阅读 1.5 + 动手 6.5：阶段 1–5 自己实现约 5 小时，看参考解答可缩到 2 小时；阶段 6 写论文评估 1.5 小时）；两周核心路线只读其中一部分，见 [00 篇路线图](00-overview.md)。

**全部参考代码：** [code/18_capstone/](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/18_capstone/)。在任意空目录里按顺序运行，输出写到 `./out`：

```bash
P=/path/to/repo/llm-fundamentals/code/18_capstone
python $P/s0_train.py         # 训练两个小模型，约 2 分钟
python $P/s1_kv_cache.py      # 阶段 1
python $P/s2_gqa.py           # 阶段 2
python $P/s3_serving.py       # 阶段 3
python $P/s4_prefix_cache.py  # 阶段 4
python $P/s5_roofline.py      # 阶段 5
```

本机（Apple M1，CPU，4 线程，FP32）全套（含 `ex_sweeps.py`）实测总耗时约 **2 分 35 秒**，其中训练约 105 秒。下文所有数字都是这台机器的真实输出。阶段 1、2、5 的 tok/s 是真实墙钟，重跑会有 ±20% 左右的波动（后台负载）；阶段 3、4 和练习 1–3 的引擎用**模拟时钟**（见 3.3 节末），TTFT、ITL、吞吐、抢占次数、峰值并发、token 数和命中率每次运行都完全相同。

| 文件 | 作用 | 对应 vLLM 组件 |
|---|---|---|
| `model.py` | 第 02 篇的 GPT + GQA + 三种前向（无缓存 / 连续缓存 / 分页） | 模型实现 + 注意力后端 |
| `engine.py` | `BlockPool`、`Engine.schedule()`、`Engine.step()` | `BlockPool`、`KVCacheManager`、`Scheduler` |
| `s0`–`s5` | 训练和 5 个阶段的验收脚本 | — |
| `ex_sweeps.py` | 动手练习 1–3 的参考解答（约 25 秒） | — |

## 0. 起点：一个训练好的小模型

模型直接复用 [第 02 篇](02-gpt-from-scratch.md) 的结构（RMSNorm、SwiGLU、pre-norm、可学习绝对位置），只改了注意力的投影，让 K/V 头数可以少于 Q 头数：

```python
self.wq  = nn.Linear(D, H * d_h, bias=False)         # W_q:  [D, H*d_h]
self.wkv = nn.Linear(D, 2 * H_kv * d_h, bias=False)  # W_kv: [D, 2*H_kv*d_h]
self.wo  = nn.Linear(H * d_h, D, bias=False)          # W_o:  [H*d_h, D]
```

两个检查点，其余完全相同：

| | D | H | H_kv | d_h | L | T（位置表） | 参数量 | 500 步后验证 loss |
|---|---|---|---|---|---|---|---|---|
| `ckpt_mha.pt` | 128 | 4 | 4 | 32 | 4 | 256 | 902,528 | 2.141 |
| `ckpt_gqa.pt` | 128 | 4 | 1 | 32 | 4 | 256 | 804,224 | 2.137 |

```
[mha] H=4 H_kv=4 params=902,528  steps=500  val_loss=2.141  train_time=53.2s
[gqa] H=4 H_kv=1 params=804,224  steps=500  val_loss=2.137  train_time=52.1s
```

模型只训练了 500 步（batch 16 × 256 字符），loss 2.14 离第 02 篇默认配置的水平还差得远，greedy 输出会陷入 `the the the` 这种重复。这对本篇没有影响：这里检验的是引擎的数学等价性和调度行为，不是生成质量。想要更像样的文本，把 `--steps` 调到 3000（约 8 分钟）。这么小的模型在 M1 上 CPU（0.15 秒/步）比 MPS（0.18 秒/步）还快，所以全程用 CPU。

## 1. 阶段 1：KV 缓存 {#stage1}

**要做什么。** 在模型上加 `forward_cached(idx, cache, pos0)`：只算新 token 的 Q/K/V，把新的 K/V 拼到缓存后面，用绝对位置 `pos0` 做因果掩码（推导见 [第 04 篇 §2](04-inference-kv-cache.md)）。

**接口与 shape。**

```python
logits, cache = model.forward_cached(idx, cache, pos0)
# idx:    [B, t]，t = prompt 长度（prefill）或 1（decode）
# cache:  长度 L 的列表，每层 (k, v) 各 [B, S_past, H_kv, d_h]；prefill 时传 None
# logits: [B, t, V]；返回的新 cache 每层 [B, S_past + t, H_kv, d_h]
```

核心只有两行拼接和一个掩码：

```python
S = pos0 + t
mask = (torch.arange(S)[None] <= torch.arange(pos0, S)[:, None])[None]   # [1, t, S]
for i, b in enumerate(self.blocks):
    q, k, v = b.attn.qkv(b.n1(x))                     # q: [B,t,H,d_h]  k,v: [B,t,H_kv,d_h]
    if cache is not None:
        k = torch.cat([cache[i][0], k], 1)            # [B, S, H_kv, d_h]
        v = torch.cat([cache[i][1], v], 1)
    new.append((k, v))
    x = x + b.attn.attend(q, k, v, mask)
    x = x + b.mlp(b.n2(x))
```

**验收测试。**

1. 同一个 64 token 的 prompt 生成 192 个 token，无缓存 greedy 和有缓存 greedy 的输出逐 token 相同。
2. 更严格：8 个不同 prompt，把有缓存时每一步的 logits 与“把整段一次喂进无缓存前向”得到的 logits 逐位比较，最大绝对误差在 FP32 舍入级别（< 1e-4）。
3. 测 tok/s，有缓存更快。

**本机实测（`s1_kv_cache.py`）：**

```
prompt=64 new=192  逐 token 一致 192/192  -> PASS
no-cache 0.429s (448 tok/s)   kv-cache 0.117s (1634 tok/s)   加速 3.65x
8 个 prompt：token 序列完全一致 8/8；logits 最大绝对误差 1.12e-05
```

**预期数字与容差。** 一致性必须是 192/192 和 8/8；logits 误差 1e-5 量级（本机三次重跑都是 1.12e-05）。加速比本机多次重跑为 3.47–3.79 倍，你的机器在 2.5–5 倍之间都正常。加速只有几倍，因为模型太小：无缓存时每步也只是几次很小的矩阵乘，时间主要花在 PyTorch 算子调度上，不是计算量（阶段 5 会量化这一点）。

<details markdown="1"><summary>参考解答</summary>

完整代码见 `model.py` 的 `forward_cached` 和 `s1_kv_cache.py` 的 `greedy_cache`。常见错误：

- 位置编码用了 `arange(t)` 而不是 `arange(pos0, pos0+t)`：decode 时每个 token 都被当成位置 0，第 2 个 token 起就不一致。
- 掩码用了 `torch.tril(ones(t, t))`：decode 时 t=1，形状和 S 对不上，或者 prefill 正确、decode 错。
- 用 BF16/FP16 比较：两条路径的加法顺序不同，偶尔在两个 token 概率几乎相等的位置选出不同 token。等价性测试一律用 FP32。
</details>

## 2. 阶段 2：GQA

**要做什么。** 让注意力支持 `H_kv < H`：K/V 只有 `H_kv` 个头，每 `H / H_kv` 个 query 头共享一组。缓存里只存 `H_kv` 个头，这是省显存的来源（每 token 字节公式见[第 04 篇 §2.2](04-inference-kv-cache.md#kv-bytes-per-token)）。

**接口与 shape。** `attend(q, k, v, mask)`，`q: [B, t, H, d_h]`，`k, v: [B, S, H_kv, d_h]`，`mask: [B 或 1, t, S]`。计算时才把 K/V 沿头维复制：

```python
g = self.H // self.Hkv
k = k.transpose(1, 2).repeat_interleave(g, dim=1)   # [B, H, S, d_h]，只在计算时展开
v = v.transpose(1, 2).repeat_interleave(g, dim=1)
s = (q.transpose(1, 2) @ k.transpose(-1, -2)) / math.sqrt(self.dh)   # [B, H, t, S]
```

生产 kernel（FlashAttention、FlashInfer）不做这次复制，而是让一组 query 头直接读同一份 K/V。这里为了代码短而复制，不影响缓存大小。

**每 token KV 字节的规范公式**（[第 04 篇 §2.2](04-inference-kv-cache.md#kv-bytes-per-token)）：

$$\text{每 token KV 字节} = L_{attn} \times 2 \times H_{kv} \times d_h \times b$$

$L_{attn}$ 是有 KV 的注意力层数，2 是 K 和 V，$b$ 是每元素字节数（这里 FP32，$b=4$）。

**验收测试。** 公式算出的字节数等于缓存张量实际占用的字节数 / token 数；GQA 版本是 MHA 的 $H_{kv}^{GQA}/H_{kv}^{MHA} = 1/4$。

**本机实测（`s2_gqa.py`）：**

```
[mha] L=4 H=4 H_kv=4 d_h=32  公式 4x2x4x32x4 = 4096 B/token  实测缓存 4096 B/token  val_loss=2.149  decode 1519 tok/s
[gqa] L=4 H=4 H_kv=1 d_h=32  公式 4x2x1x32x4 = 1024 B/token  实测缓存 1024 B/token  val_loss=2.143  decode 1670 tok/s
Qwen3-8B: 147456 B/token = 144 KiB；若用 MHA（H_kv=32）为 576 KiB，GQA 省 4 倍
  32K 上下文单序列 KV = 4.50 GiB（GQA） vs 18.00 GiB（MHA）
```

**预期数字与容差。** 字节数必须精确相等（4096、1024、147456）。两个模型验证 loss 相差 < 0.02：这次 GQA 反而略低，但它参数少 11%，两者又都欠训练，这个差距说明不了 GQA 的质量代价。decode tok/s 两者接近（±15%）：这个模型的 KV 只有几百 KB，读 KV 不是瓶颈，所以 GQA 在本机不提速；它在大模型长上下文下省的是显存和带宽（阶段 5 的 32K 一行）。Qwen3-8B 的参数来自 [config.json](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)：36 层、`num_key_value_heads=8`、`head_dim=128`、BF16。

<details markdown="1"><summary>参考解答</summary>

见 `model.py` 的 `Attn`。要点：`wkv` 输出 `2*H_kv*d_h`，`view(B, t, 2, H_kv, d_h).unbind(2)` 拆成 K、V；`repeat_interleave`（不是 `repeat`）保证 query 头 0..g-1 共享 KV 头 0。用 `repeat` 会让头 0 和头 H_kv 共享，训练时不报错，但和其他实现的权重不兼容。
</details>

## 3. 阶段 3：分页 KV + 连续批处理 + chunked prefill {#stage3}

这是本篇的主体。先玩一下交互图：它用和 `engine.py` 相同的调度算法回放 10 个请求（不跑模型，只算 token 和块）。上半部分每一列是一步，颜色是请求，半透明是 prefill、不透明是 decode，红虚线是 token 预算；下半部分是 48 个物理块，数字是引用计数，黑框表示这个块在前缀缓存的哈希表里。

<div class="viz" id="viz-18-engine"></div>
<script src="/llm-fundamentals/assets/18-engine-replay.js"></script>

试三件事（默认预算 64，跑完 10 个请求）：把预算拉到 16，长 prompt 被切成很多段，平均 TTFT 从 2.1 步变成 19.5 步；关掉“前缀缓存”，实际 prefill 计算从 572 token 涨到 1166 token，并出现 3 次抢占（多出的部分里有抢占后的重算）；开着共享系统提示和前缀缓存时，前 3 个块的引用计数最高到 8。

### 3.1 块池与块表

**要做什么。** KV 不再按请求连续存放，而是放进一个固定大小的池：

```python
# [L, 2(K/V), num_blocks * BLOCK, H_kv, d_h]，BLOCK = 16
self.kv = torch.zeros(c.L, 2, num_blocks * BLOCK, c.H_kv, c.d_h)
```

每个请求有一张块表 `table: list[int]`，第 `i` 个逻辑块（位置 `16i .. 16i+15`）存在物理块 `table[i]`。位置 `p` 对应的槽位（slot）：

$$\text{slot}(p) = \text{table}[\lfloor p/16 \rfloor] \times 16 + (p \bmod 16)$$

`BlockPool` 管理空闲块和引用计数：`alloc()` 从空闲队列头部取一块，`release()` 引用计数减到 0 就放回队尾。

### 3.2 分页前向

**接口。** `forward_paged(segs, pool) -> logits [n_seg, V]`。`segs` 的每一项是一个请求这一步要算的新 token：`(tokens, start_pos, slots)`，`slots` 是从位置 0 到 `start_pos + len(tokens) - 1` 的槽位列表。prefill 的一块和 decode 的 1 个 token 用同一个接口，放在同一个批里。

```python
for i, b in enumerate(self.blocks):
    q, k, v = b.attn.qkv(b.n1(x))                 # x: [B, tq, D]；k,v: [B, tq, H_kv, d_h]
    pool[i, 0, wv] = k[valid]                     # 新 token 的 K/V 写进各自的槽位
    pool[i, 1, wv] = v[valid]
    K, Vv = pool[i, 0][read], pool[i, 1][read]    # 按块表收集整段上下文：[B, S, H_kv, d_h]
    x = x + b.attn.attend(q, K, Vv, mask)         # mask[b, j, s] = s <= start_b + j
    x = x + b.mlp(b.n2(x))
```

`tq` 和 `S` 是这一批里最长的新 token 数和最长上下文，短的补零并用 `valid`/`mask` 屏蔽。vLLM 不补零：它把所有请求的 token 拼成一条序列，注意力 kernel 直接按块表读 KV（[第 07 篇](07-serving-systems.md)）。补零版本浪费计算，但数学上等价，便于验证。

### 3.3 调度器：一个 token 预算

**要做什么。** `Engine.schedule()` 每步执行一次（对应 vLLM V1 `Scheduler.schedule()`，[第 07 篇](07-serving-systems.md)）：

1. 先遍历 running 队列：每个请求要补 `len(seq) - computed` 个 token（decode 时是 1，prefill 未完成时是剩余 prompt），取 `min(差额, 剩余预算)`。块不够就抢占 running 队尾的请求：释放它的全部块、`computed` 清零、放回 waiting 队首，之后重算。
2. 再从 waiting 队列按到达顺序接新请求，直到预算用完或 running 数达到 `max_seqs`。新请求的 prompt 只能拿到剩余预算那么多 token，这就是 chunked prefill：长 prompt 分几步算完，期间正在 decode 的请求每步照常出 token。
3. `step()` 调用 `forward_paged`，一段算到了序列末尾就 greedy 采样一个 token。

```python
while i < len(self.running) and budget > 0:
    r = self.running[i]
    n = min(len(r.seq) - r.computed, budget)
    while not self._ensure_blocks(r, r.computed + n):
        victim = self.running.pop()               # 抢占最后加入的请求（重算式）
        self._free(victim); self.waiting.insert(0, victim)
        if victim is r: n = 0; break
    if n == 0: break
    segs.append((r, n)); budget -= n; i += 1
```

**时钟。** 如果用真实墙钟决定“请求是否已经到达”，同一负载在快机器和慢机器上、在空闲和繁忙时，每一步接纳的请求不同，TTFT、峰值并发、抢占次数都会变，没法给出可核对的预期数字。所以 `Engine` 默认用模拟时钟：每执行一步，时钟前进 $0.8 + 0.02 \times$（本步 token 数）毫秒（两个常数取自本机实测的量级：单 token decode 一步约 0.9 ms，128 token 的一步约 3 ms）；没有可运行的请求时直接跳到下一个到达时刻。到达、TTFT、ITL、吞吐全按这个时钟算，模型照常真算（输出一致性是真的）。想看真实时间，用 `Engine(..., clock="wall")`，这时只有方向性结论可比。

**验收测试。**

1. 48 个请求经过引擎后的输出，与阶段 1 的单请求 `greedy_cache` 逐 token 一致（48/48）。这同时验证了块表寻址、补零掩码、chunked prefill 和抢占后重算。
2. 报告：输出吞吐、TTFT（首 token 延迟，Time To First Token）p50/p99、ITL（相邻输出 token 间隔，Inter-Token Latency）p50/p99、块利用率。
3. 和“同一引擎 `max_seqs=1`”（一次只服务一个请求）比较。

**负载。** 48 个请求，prompt 21–156 字符（均值 99），输出 18–96（均值 53），泊松到达 40 请求/秒；KV 池 96 块 × 16 = 1536 token；token 预算 128，`max_seqs=16`。块利用率 = 已写 KV 的 token 数 / 已分配块的容量；“朴素连续分配”假设每个运行中的请求按最大长度 T=256 预留连续空间（PagedAttention 之前的做法）。

**本机实测（`s3_serving.py`，模拟时钟，每次运行相同）：**

```
[无批处理 max_seqs=1] 48 请求  模拟耗时 2.22s  输出吞吐 1155 tok/s  steps=2564  平均每步段数 1.0  抢占 0
    TTFT p50 375 ms  p99 893 ms   ITL p50 0.8 ms  p99 0.8 ms
    输出与单请求 greedy 一致 48/48；prefill 4759 tok / decode 2516 tok；峰值并发 1
    块利用率（已写 KV / 已分配块容量）均值 94.0%；朴素连续分配（每请求预留 T=256）同一时刻利用率 52.9%
[连续批处理 budget=128] 48 请求  模拟耗时 1.33s  输出吞吐 1921 tok/s  steps=1235  平均每步段数 2.1  抢占 0
    TTFT p50 4 ms  p99 8 ms   ITL p50 0.9 ms  p99 3.4 ms
    输出与单请求 greedy 一致 48/48；prefill 4759 tok / decode 2516 tok；峰值并发 6
    块利用率（已写 KV / 已分配块容量）均值 94.5%；朴素连续分配（每请求预留 T=256）同一时刻利用率 54.6%
连续批处理 vs 无批处理：吞吐 1.66x，TTFT p50 375→4 ms，ITL p50 0.8→0.9 ms
[突发到达 连续批处理] 48 请求  模拟耗时 0.45s  输出吞吐 5652 tok/s  steps=296  平均每步段数 8.9  抢占 39
    TTFT p50 183 ms  p99 365 ms   ITL p50 1.0 ms  p99 3.4 ms
    输出一致 48/48；峰值并发 14；块利用率 94.8% vs 朴素 55.7%
同一个 1536-token 池：朴素连续分配最多容纳 6 个请求（每个预留 256）
```

**怎么读这些数字。**

- **吞吐 1.66 倍，TTFT p50 从 375 ms 降到 4 ms。** 无批处理时请求排队，后到的请求要等前面的全部生成完；连续批处理时新请求下一步就能进批。代价是 ITL：p50 从 0.8 ms 到 0.9 ms，p99 从 0.8 ms 到 3.4 ms——有新 prompt 的 prefill 块拼进来的那几步明显变长。这就是“吞吐/TTFT 换 ITL”的基本 tradeoff。
- **块利用率约 94–95%，朴素连续分配约 55%。** 分页只浪费每个请求最后一块里没写满的部分（平均半块 = 8 token）；朴素做法按 256 预留，而这批请求平均只用到约 150。在同一个 1536 token 的池里，朴素做法最多同时放 6 个请求，突发场景下分页做到了峰值 14 个。
- **突发到达时抢占 39 次。** 48 个请求几乎同时到达，调度器按 prompt 需要接纳请求，decode 往后长时块不够，只能抢占重算。vLLM 也是这么做的（接纳时不为未来的输出预留块），所以生产里 KV 池大小和 `max_num_seqs` 要按负载调，抢占次数是要监控的指标。
- **prefill 4759 token、decode 2516 token**：prefill 的 token 数接近 decode 的两倍，但它们大多是批量算的，所以 steps 主要由 decode 决定。

**预期数字与容差。** 一致性必须 48/48（三种配置都是）。因为用模拟时钟，上面所有数字（包括 TTFT、ITL、吞吐、峰值并发 6/14、抢占 39）在任何机器上都应逐字相同；如果不同，说明你的调度逻辑和参考实现有差异，可以逐步对比 `schedule()` 的输出。改成 `clock="wall"` 后，只能期待方向一致：连续批处理吞吐高于无批处理、TTFT 低一到两个数量级、ITL 略高；突发场景有抢占。

<details markdown="1"><summary>参考解答</summary>

见 `engine.py`。几个容易错的地方：

- **补零行的掩码。** 补出来的查询行如果全被屏蔽，softmax 是 `-inf/-inf = NaN`，NaN 会经过残差传到同一批的其他请求吗？不会（行之间独立），但会污染写进池子的 K/V 吗？会：补零位置如果也写入池子，就覆盖了槽位 0 的真实数据。参考实现只写 `valid` 位置，并让补零行看位置 0 以避免 NaN。
- **什么时候采样。** 只有一段算到 `len(seq)` 时才采样；chunked prefill 的中间块不采样，否则会多出 token。
- **抢占后重算的范围。** 重算的是 `prompt + 已生成的 out`，不是只算 prompt。`seq` 属性返回两者拼接。
- **结束条件。** 生成第 `max_new` 个 token 后立刻释放块，它的 K/V 不需要写入。
</details>

## 4. 阶段 4：前缀缓存

**要做什么。** 多个请求共享同一段系统提示时，它的 K/V 只算一次。按 vLLM 的做法（[第 07 篇](07-serving-systems.md)）：

- 每个写满的块算一个链式哈希 `h_i = hash(h_{i-1}, 这 16 个 token)`，登记到 `cached: hash -> 物理块`。链式保证“同样的 16 个 token 出现在不同前缀后面”不会误命中。
- 新请求接纳时，从第 0 块开始逐块查哈希，命中就把物理块加进自己的块表、引用计数 +1、`computed += 16`，第一次不命中就停。最多匹配到 `len(prompt) - 1`，至少留 1 个 token 要算，才能得到第一个输出 token 的 logits。
- 引用计数归零的块进 LRU 空闲队列尾部，但哈希登记保留；被分配出去时才从 `cached` 删除（淘汰）。所以“空闲”和“可命中”可以同时成立，交互图里的黑框白底块就是这种状态。

```python
def _match_prefix(self, r):
    h, n_full = None, (len(r.prompt) - 1) // BLOCK
    for i in range(n_full):
        h = hash((h, tuple(r.prompt[i * BLOCK:(i + 1) * BLOCK])))
        b = self.pool.cached.get(h)
        if b is None:
            break
        self.pool.touch(b)              # 引用 +1；若在空闲队列中则取出
        r.table.append(b); r.hashes.append(h); r.computed += BLOCK
```

**验收测试。** 48 个请求，prompt = 96 字符共享系统提示（正好 6 块）+ 8–48 字符私有部分。开/关前缀缓存各跑一次，输出都与单请求 greedy 一致；命中率 = 直接复用的 prompt token / 全部 prompt token。

**理论上限。** 第一个请求必然不命中，其余 47 个各命中 96 token：$47 \times 96 / 5878 = 76.8\%$。

**本机实测（`s4_prefix_cache.py`，模拟时钟）：**

```
[前缀缓存 关] 48 请求  模拟耗时 1.23s  输出吞吐 2218 tok/s  steps=1175  平均每步段数 2.3  抢占 0
    TTFT p50 4 ms  p99 9 ms   ITL p50 0.9 ms  p99 3.4 ms
    命中率 0.0%（0/5878 prompt token）；实际 prefill 计算 5878 tok；输出一致 48/48
[前缀缓存 开] 48 请求  模拟耗时 1.22s  输出吞吐 2228 tok/s  steps=1233  平均每步段数 2.2  抢占 0
    TTFT p50 2 ms  p99 3 ms   ITL p50 0.9 ms  p99 1.5 ms
    命中率 76.8%（4512/5878 prompt token）；实际 prefill 计算 1366 tok；输出一致 48/48
```

**怎么读这些数字。** 命中率正好达到理论上限 76.8%。prefill 计算量从 5878 降到 1366 token（4.3 倍）。省下的 prefill 体现在延迟上：TTFT p50 4→2 ms、p99 9→3 ms，ITL p99 3.4→1.5 ms（拼进批里的 prefill 块变短，带着它的那一步也变短）。吞吐几乎不变（2218 vs 2228 tok/s），因为这个负载是泊松到达 40 请求/秒，总耗时主要由“最后一个请求什么时候到、要生成多少 token”决定，引擎并不饱和。负载更重、池子更紧时，前缀缓存还会减少抢占（共享块只占一份池子），收益会更大。

**预期数字与容差。** 上面所有数字每次运行相同（模拟时钟）：命中率 76.8%（4512/5878），开缓存时 prefill 1366 token，两种配置抢占都是 0。

<details markdown="1"><summary>参考解答</summary>

见 `engine.py` 的 `BlockPool`、`_match_prefix`、`_register_full_blocks`。常见错误：

- 不留最后一个 token：prompt 恰好是 16 的倍数且全部命中时，这一步没有 token 要算，拿不到 logits，请求卡死。
- 释放块时从 `cached` 删除哈希：等于每个请求结束后缓存就清空，命中率只剩“同时在跑的请求之间”的共享。
- 块释放顺序：参考实现逆序释放（尾部块先进 LRU 队列、先被淘汰），让共享前缀块活得更久。vLLM 的 `KVCacheManager.free()` 也是逆序释放。
</details>

## 5. 阶段 5：roofline 预测（估算）

**要做什么。** 用 [第 05 篇 §5](05-gpu-performance-model.md) 的模型：单请求 decode 每步要把全部权重和已有 KV 从显存读一遍，计算量相对很小，所以

$$\text{tok/s 上限} \approx \frac{\text{显存带宽}}{\text{每 token 读取的权重字节} + \text{每 token KV 字节} \times \text{上下文长度}}$$

权重字节只算线性层和输出层（输入 embedding 每 token 只查一行，忽略）：每层注意力 $D \cdot H d_h + 2 D \cdot H_{kv} d_h + H d_h \cdot D$，MLP $3 D \cdot ff$，输出层 $D \cdot V$，乘以 $b$。

**先在本机验证模型能不能用。** 对玩具模型（FP32，每 token 读 3.21 MB）：

```
[本机 CPU] 测得读带宽 47 GB/s；玩具模型每 token 读 3.21 MB -> 带宽上限 14,760 tok/s；实测 1,664 tok/s（11.3%）
           实测每步 0.60 ms，带宽下限只需 0.068 ms：时间几乎全花在算子调度/Python 开销
```

本机 CPU 读带宽多次测得 29–47 GB/s（波动大），实测只达到带宽上限的 10–18%。这个模型太小，每步 4 层 × 十几个算子的调度开销（几百微秒）远大于读 3 MB 数据的时间。所以**roofline 只对“读取量足够大”的模型有效**。

**放大到 Qwen3-8B @ H100 SXM。** 同一个结构，维度换成 Qwen3-8B 的 config（D=4096、L=36、H=32、H_kv=8、d_h=128、ff=12288、V=151936、BF16）：

```
[Qwen3-8B BF16, ctx=  640] 权重 15.14 GB + KV 0.094 GB  H100 规格 3.35 TB/s: 上限 220 tok/s（4.55 ms/token）
[Qwen3-8B BF16, ctx=  640] 权重 15.14 GB + KV 0.094 GB  H100 实测 3.04 TB/s: 上限 200 tok/s（5.00 ms/token）
[Qwen3-8B BF16, ctx= 8192] 权重 15.14 GB + KV 1.208 GB  H100 规格 3.35 TB/s: 上限 205 tok/s（4.88 ms/token）
[Qwen3-8B BF16, ctx=32768] 权重 15.14 GB + KV 4.832 GB  H100 规格 3.35 TB/s: 上限 168 tok/s（5.96 ms/token）
```

<div class="callout"><strong>这是估算，不是实测。</strong>本机没有 H100。下面的“公开实测”来自第三方，不是本系列复现的结果。</div>

**和公开数字比。** Brian Woods 的独立测试 [What is an H100 actually doing?](https://brian.biz/h100)（H100 80GB SXM，vLLM 0.27.1，`vllm bench serve` 随机数据集，128 token 输入 / 1024 token 输出，并发 1，每次测量前清空前缀缓存）报告 Qwen3-8B BF16 单请求 **149.9 tok/s，6.63 ms/token**；他在同一张卡上实测 HBM 带宽 3.044 TB/s（规格 3.35 TB/s 的 91%）。另一份第三方测试 [waynehacking8/trtllm-triton-serving](https://github.com/waynehacking8/trtllm-triton-serving) 在单张 H100、vLLM、BF16、并发 1 下报告 145 tok/s。

| | tok/s | ms/token |
|---|---|---|
| 预测上限（规格带宽 3.35 TB/s，上下文约 640） | 220 | 4.55 |
| 预测上限（该卡实测带宽 3.04 TB/s） | 200 | 5.00 |
| 公开实测（vLLM 0.27.1，并发 1） | 149.9 | 6.63 |

按本文的口径，实测是规格带宽上限的 68%、实测带宽上限的 75%。原作者用的是另一个口径：他把磁盘上的全部权重 15.26 GiB = 16.38 GB 都算作每 token 读取量（包括 0.62B 参数、1.24 GB 的输入 embedding 表），得到上限 3.044e12 / 16.38e9 = 185.8 tok/s，实测为其 81.1%。两个口径差在 embedding：decode 每步每个序列只把当前 token 那一行 embedding（4096 × 2 字节 = 8 KB）读进来，不会扫整张表，所以本文不计入；输出层（lm_head）是完整的矩阵乘，要整张读，两种口径都计入。原作者的口径给出更保守（更低）的上限，作为“磁盘大小 / 带宽”的快速估算也说得通。按本文口径，差出来的约 1.6 ms/token 去了哪：该文关掉 CUDA graph 后并发 1 吞吐降到约一半，说明每步有大量固定开销（kernel 启动等），CUDA graph 去掉了其中大部分；剩下的部分作者归因于注意力、采样和调度，没有做 kernel 级拆分。这和本机玩具模型是同一个现象，只是比例小得多：模型越大，每步读的字节越多，固定开销占比越小。

**验收。** 你的预测数字应和上表一致到 ±1%（是纯算术，口径同上）；能用一句话说清实测为什么达不到上限。

<details markdown="1"><summary>参考解答</summary>

见 `s5_roofline.py` 的 `decode_bytes`。手算核对：每层注意力 $4096 \times 4096 \times 2 + 4096 \times 1024 \times 2 = 41.9$M，MLP $3 \times 4096 \times 12288 = 151.0$M，36 层共 6.95B；输出层 0.62B；合计 7.57B × 2 字节 = 15.14 GB，与 [第 05 篇](05-gpu-performance-model.md) 的 15.1 GB 一致。上下文 640 时 KV 只有 $147456 \times 640 = 94$ MB，不到权重的 1%；上下文 32K 时 KV 4.8 GB，接近权重的 1/3，这时 GQA（阶段 2）开始直接决定 decode 速度。

口径差异：把输入 embedding（0.62B）也算进每 token 读取量，上限会低约 8%（这正是原作者 185.8 tok/s 的口径）；它不算错，只是更保守——decode 实际只读每个 token 对应的一行，所以本文不计入。常见错误：用 BF16 稀疏算力或 FP8 规格当分母；忘了 tok/s 上限是“单请求”的，并发 64 时每步读一遍权重服务 64 个请求，总吞吐远高于此（该文并发 64 实测 6742 tok/s）。
</details>

## 6. 阶段 6：用一页纸评估一篇新论文

**要做什么。** 从 arXiv 选一篇 2025–2026 年的推理侧论文（KV 压缩、稀疏注意力、调度、前缀缓存、投机解码都可以），按 [第 14 篇的检查清单](14-reading-papers.md) 写一页评估。你刚刚亲手写了块表、调度器和前缀缓存，所以第二步（对照生产基线）和第四步（代价）这次要具体到组件：它改的是 `BlockPool`、`schedule()` 还是注意力 kernel？和分页 KV、前缀缓存、chunked prefill 能不能共存？

**模板（复制后填写，总长不超过一页）：**

```markdown
# <论文标题>（arXiv <编号>，<机构>，<日期>）

一句话：它改了什么，换来了什么，代价是什么。

## 1. 改的是哪一层
- 层：模型结构 / 后训练 / 训练无关推理方法 / kernel / 服务系统 / 存储
- 是否需要训练：<是/否；原文 §x.x 原句>
- 在本篇引擎里对应：<model.py 的哪个函数 / engine.py 的哪个类或方法>

## 2. 对照的是不是生产基线
- 基线引擎与版本：<vLLM/SGLang/HF/自研>；KV 精度：<BF16/FP8/NVFP4>
- 是否开了前缀缓存、连续批处理、CUDA graph：<是/否/未说明>
- 测试模型：<名字>，是否 GQA/MLA/混合架构
- 缺的基线：<应当比较但没比较的方法>

## 3. 指标
- prefill 还是 decode 受益：<TTFT / TPOT / ITL / 吞吐>，原文 §x.x
- 并发数与上下文长度：<数值>
- 质量评测：<任务>，是否只有大海捞针
- 数字来源：<同行评审 / 自报 / 有无复现脚本>

## 4. 代价转移到了哪里
| 维度 | 结论（附原文出处） |
|---|---|
| 显存 | |
| 带宽 / I/O | |
| 额外计算 | |
| 精度 | |
| 重训成本 | |
| 与分页 KV / 前缀缓存 / 投机解码兼容性 | |

## 5. 用 roofline 粗算一次
- 在 <模型> @ <GPU> 上，它改变了每 token 读取字节的哪一项？预测 decode 上限从 __ 变成 __。

## 6. 结论
- 适合谁采用；离生产多远；如果要跟进，第一件要复现的实验是什么。
```

**验收。** 五项必须都有：需要/不需要训练（附原文节号）；基线是否生产基线；prefill 还是 decode 受益；和本篇引擎哪个组件对应；一个 roofline 粗算数字。

<details markdown="1"><summary>参考解答</summary>

格式参照 [第 14 篇的 HorizonKV 结论](14-reading-papers.md) 和 MoBA 一节。以 MoBA（[arXiv 2502.13189](https://arxiv.org/abs/2502.13189)）为例，第 1 节应写“模型结构层，需要继续预训练；对应 `Attn.attend` 的掩码，改成按块 top-k”；第 3 节应写“§3.3：decode 回到全注意力，只有 prefill 受益”；第 5 节应写“decode 每 token 读取字节不变（KV 全保留），Qwen3-8B @ H100 的 decode 上限不变”。没有唯一答案，但缺任何一项都算没完成。
</details>

<div class="callout prod"><strong>生产中怎么做：</strong>本篇每个组件在 vLLM V1（<code>vllm/v1/core/</code>）里都有直接对应，下表的类名和方法名按 2026-12 的 main 分支源码核对：

<table>
<tr><th>本篇</th><th>vLLM V1</th><th>生产版本多做了什么</th></tr>
<tr><td><code>BlockPool</code>（引用计数、LRU 空闲队列、<code>cached</code> 哈希表）</td><td><code>block_pool.py</code> 的 <code>BlockPool</code>（<code>get_new_blocks</code>、<code>touch</code>、<code>free_blocks</code>、<code>cache_full_blocks</code>）；空闲队列是 <code>kv_cache_utils.py</code> 的 <code>FreeKVCacheBlockQueue</code>（双向链表）</td><td>块哈希用 <code>hash_block_tokens</code>，键里还包括 LoRA、多模态输入等额外信息；支持 KV 事件发布给外部缓存</td></tr>
<tr><td><code>_match_prefix</code> / <code>_ensure_blocks</code> / <code>_free</code></td><td><code>kv_cache_manager.py</code> 的 <code>KVCacheManager.get_computed_blocks</code>、<code>allocate_slots</code>、<code>free</code></td><td>按 KV cache group 管理（混合模型里全注意力层、滑动窗口层、Mamba/线性注意力层各有一组）</td></tr>
<tr><td><code>Engine.schedule()</code>，<code>token_budget</code>，<code>max_seqs</code></td><td><code>sched/scheduler.py</code> 的 <code>Scheduler.schedule()</code>，预算来自 <code>max_num_batched_tokens</code>，并发上限 <code>max_num_seqs</code>；抢占在 <code>_preempt_request</code></td><td>同一个预算循环还处理投机解码的草稿 token、编码器输入、KV connector（prefill/decode 分离时跨机传 KV）</td></tr>
<tr><td><code>forward_paged</code>（补零 + 收集）</td><td>注意力后端（FlashAttention / FlashInfer）直接按块表读 KV，所有请求 token 拼成一条不补零的序列</td><td>CUDA graph 按批大小分档捕获，消除阶段 5 看到的 kernel 启动开销</td></tr>
<tr><td>GQA <code>repeat_interleave</code></td><td>kernel 内部让一组 query 头共享同一份 K/V，不复制</td><td>KV 常用 FP8，新模型开始用 NVFP4（见第 16 篇）</td></tr>
</table>

几个默认值：vLLM 的 <code>block_size</code> 不填时由平台/注意力后端决定（CUDA 上常见 16），本篇固定 16；前缀缓存默认开启（<code>enable_prefix_caching: bool = True</code>）；抢占默认是重算而不是换出到 CPU（见第 07 篇）。SGLang 的做法不同：前缀缓存用基数树（RadixAttention）按 token 粒度匹配，而不是按块哈希。</div>

## 读论文时怎么定位

做完这个项目后，读推理侧论文可以直接问“它改了引擎里的哪几行”：

- **只改 `forward_paged` 里的注意力计算、数学等价**（FlashAttention 类 kernel）：看 kernel 级带宽/算力利用率，不需要质量评测。
- **改注意力读哪些 KV**（Quest、DSA、QSA 等稀疏注意力，[第 12 篇](12-sparse-attention.md)）：阶段 5 的公式里 KV 那一项变小；要看它在长上下文 decode 下才有收益，短上下文时 KV 不到权重的 1%。
- **改每 token KV 字节**（GQA、MLA、KV 量化）：阶段 2 的公式；同时改变池子能容纳的并发数，进而影响阶段 3 的抢占次数。
- **改 `BlockPool` 或调度**（新的淘汰策略、跨请求 KV 持久化、prefill/decode 分离）：看阶段 3/4 那几个指标（TTFT、ITL、命中率、抢占），尤其要看负载形状是否和你的一样；本篇的负载只要把共享前缀去掉，命中率就从 76.8% 掉到 0。
- **改模型结构**（线性注意力混合、MoE）：引擎里 `BlockPool` 要按层组分开管理，前缀缓存对线性注意力的递推状态要另外设计（vLLM 的 Mamba 组前缀缓存就是为此加的）。

## 动手练习

**练习 1：改块大小。** 把 `engine.BLOCK` 改成 8 和 32（KV 池总容量保持 1536 token，即 `num_blocks` 改为 192 或 48），重跑阶段 3 和阶段 4 的负载。**预期：**（本机实测，`ex_sweeps.py`，模拟时钟下每次相同）阶段 3 负载的块利用率 BLOCK=8/16/32 分别为 97.3% / 94.5% / 89.6%；阶段 4 命中率三种都是 76.8%；输出全部 48/48 一致。

<details markdown="1"><summary>参考解答</summary>

参考代码：[ex_sweeps.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/18_capstone/ex_sweeps.py)，运行约 30 秒。

```
BLOCK= 8  s3 负载块利用率 97.3%  抢占 0  一致 48/48 | s4 命中率 76.8%  一致 48/48
BLOCK=16  s3 负载块利用率 94.5%  抢占 0  一致 48/48 | s4 命中率 76.8%  一致 48/48
BLOCK=32  s3 负载块利用率 89.6%  抢占 0  一致 48/48 | s4 命中率 76.8%  一致 48/48
```

利用率可以手算：每个运行中请求平均浪费约 BLOCK/2 个 token，平均 KV 长度约 150，BLOCK=32 时约 $150/(150+16) \approx 90\%$。命中率不变，因为共享前缀 96 正好是 8、16、32 的倍数；如果把共享前缀改成 100 字符，三种块大小都只能命中 96，尾部 4 个字符永远不缓存，这是块粒度相对 SGLang token 粒度的代价。块越小利用率越高，但块表越长，GPU 注意力 kernel 每读一块都要查一次表，所以生产上不会取很小的块。
</details>

**练习 2：改 token 预算。** 把 `token_budget` 改成 32 和 512，重跑阶段 3 的负载（泊松到达）。**预期：**（本机实测，模拟时钟下每次相同）预算 32 时 TTFT p50 从 3.5 ms 涨到 6.7 ms，ITL p99 从 3.4 ms 降到 1.4 ms，steps 从 1235 增到 1264；预算 512 和 128 几乎一样。

<details markdown="1"><summary>参考解答</summary>

```
budget= 32  TTFT p50   6.7 ms  ITL p50 0.9 ms p99   1.4 ms  steps 1264  一致 48/48
budget=128  TTFT p50   3.5 ms  ITL p50 0.9 ms p99   3.4 ms  steps 1235  一致 48/48
budget=512  TTFT p50   3.5 ms  ITL p50 0.9 ms p99   3.3 ms  steps 1231  一致 48/48
```

预算小，每步短，正在 decode 的请求出 token 更平稳（ITL p99 低），但新请求的 prompt 要分很多步才能算完（TTFT 高）。预算 512 和 128 差不多，是因为这个负载最长的 prompt 只有 156，预算 128 时最多切成 2 块；换成几千 token 的 prompt，预算大的配置会在接纳长 prompt 的那一步出现 ITL 尖峰。这就是 vLLM `max_num_batched_tokens` 的 tradeoff，Sarathi-Serve 研究的就是怎么选它。这里的毫秒数来自模拟时钟的步长模型（每步 0.8 ms + 0.02 ms/token），所以“prefill 块让一步变长”被直接编码进了模型；用 `clock="wall"` 重跑，方向相同，具体数字随机器和负载变。
</details>

**练习 3：加一个优先级。** 给请求加 `priority`，接纳时高优先级先进，抢占时先抢优先级最低、到达最晚的。用阶段 3 的突发负载，随机指定 8 个高优先级。**预期：**（本机实测，模拟时钟）FCFS 下高优先级 TTFT p99 319 ms；优先级调度下降到 13 ms，低优先级几乎不变（366 → 368 ms）；输出仍然 48/48 一致。

<details markdown="1"><summary>参考解答</summary>

`ex_sweeps.py` 的 `PrioEngine` 只重写了 `schedule()` 开头两行：waiting 按 `(-priority, arrival)` 排序；running 也按同样的键排序，这样父类里的 `self.running.pop()` 弹出的就是优先级最低、最晚到达的请求。

```
FCFS     高优先级 TTFT p99    319 ms  低优先级 p99    366 ms  抢占 39  一致 48/48
priority 高优先级 TTFT p99     13 ms  低优先级 p99    368 ms  抢占 37  一致 48/48
```

这对应 vLLM 的 `--scheduling-policy priority`（默认 `fcfs`）。输出一致性不受影响，因为调度顺序不改变每个请求自己的计算。
</details>

**练习 4：把阶段 5 换成 FP8 权重。** 只改 `decode_bytes` 的 `b`（权重 1 字节、KV 仍 2 字节），预测 Qwen3-8B @ H100 的上限，并和 [第 16 篇](16-quantization.md) 的结论对照。**预期：**上下文 640 时上限约 437 tok/s（规格带宽），是 BF16 的约 2 倍；32K 上下文时 KV 占比变大，提升明显小于 2 倍。

<details markdown="1"><summary>参考解答</summary>

权重 7.57 GB + KV 0.094 GB = 7.66 GB，3.35e12 / 7.66e9 ≈ 437 tok/s。32K 时 7.57 + 4.83 = 12.4 GB → 270 tok/s，只比 BF16 的 168 快 1.6 倍。所以长上下文下只量化权重不够，还要量化 KV 或用更省 KV 的结构。实际能拿到多少还取决于 FP8 GEMM kernel 在小批大小下的效率，这里只是上限。
</details>

## 自检：你现在应该能

1. 给定 L、H_kv、d_h、b，写出每 token KV 字节，并算出 Qwen3-8B BF16 是 147,456 字节、32K 上下文单序列 4.5 GiB。
2. 写一个 `forward_cached`，并用“逐 token 一致 + logits 误差 1e-5 量级”证明它和无缓存前向等价。
3. 给定块表和位置 p，算出槽位；解释为什么分页的块利用率约 95% 而按最大长度预留约 55%。
4. 说出 token 预算调度一步里的顺序（先 running、再 waiting、块不够抢占谁），以及 chunked prefill 为什么让 TTFT 下降、ITL 上升。
5. 不看代码，估出 Qwen3-8B 在 H100 上单请求 decode 上限约 220 tok/s，并解释实测约 150 tok/s 差在哪。

## 延伸阅读

- [vLLM 架构概览](https://docs.vllm.ai/en/latest/design/arch_overview/)、[前缀缓存设计文档](https://docs.vllm.ai/en/stable/design/prefix_caching/)：本篇 `engine.py` 的原型；读完再看 `vllm/v1/core/block_pool.py`、`kv_cache_manager.py`、`sched/scheduler.py` 三个文件。
- Kwon et al.，[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)（SOSP 2023）：块表与引用计数的原始论文。
- Agrawal et al.，[Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://arxiv.org/abs/2403.02310)（OSDI 2024）：chunked prefill 与 token 预算调度。
- Zheng et al.，[SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)（NeurIPS 2024）：RadixAttention，按 token 粒度的前缀缓存。
- Brian Woods，[What is an H100 actually doing?](https://brian.biz/h100)：阶段 5 引用的第三方实测，示范了“先预测再测量”和基准测试里前缀缓存造成的虚高。
- Karpathy，[nanoGPT](https://github.com/karpathy/nanoGPT)：第 02 篇模型的参照实现。
