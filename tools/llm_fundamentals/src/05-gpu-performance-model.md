---
title: GPU 性能模型：显存层次、算术强度与 roofline
desc: 用"算力 vs 带宽"两个数估算任何算子和一次 decode 的耗时上限；在 Mac 上实测 matmul TFLOPS、内存带宽并画出 roofline。
date: 2026/12/26
---

## 这一篇解决什么问题

[04 篇](04-inference-kv-cache.md)说 prefill 受算力限制、decode 受带宽限制。本篇把这句话变成可以计算的模型：给定硬件的峰值算力和带宽、给定算子的计算量和搬运量，算出它最快能跑多快、瓶颈在哪、加 batch 或换精度能改善多少。

**读完能做什么：** 不跑代码，估出 8B 模型在 H100/B200/Mac 上单用户 decode 的 tok/s 上限；判断一个 kernel 是该优化计算还是该优化访存；看懂 kernel 融合、CUDA graph 为什么能提速。

**预计用时：** 全篇约 5 小时（阅读 2 + 动手 3）；两周核心路线只读其中一部分，见 [00 篇路线图](00-overview.md)。

讲解顺序参考 Google DeepMind 的 *How To Scale Your Model* 第 1 章（roofline）：先分别算"计算时间"和"搬运时间"，再定义算术强度，然后画 roofline，最后落到矩阵乘。硬件数字来自 NVIDIA 官方规格页和 Hopper 架构白皮书博客。

## 1. 两个时间：算和搬

任何一个算子（矩阵乘、加法、softmax）在 GPU 上的耗时，至少是下面两者中较大的那个：

$$T_{\text{math}} = \frac{\text{FLOPs}}{\text{峰值 FLOP/s}}, \qquad T_{\text{mem}} = \frac{\text{搬运字节数}}{\text{显存带宽 (bytes/s)}}$$

- FLOPs：浮点运算次数，一次乘法和一次加法各算 1 次；
- 搬运字节数：从显存（HBM）读进来和写回去的总字节；
- 两项可以重叠（计算单元算这一块时，访存单元在搬下一块），所以下界是 $\max(T_{\text{math}}, T_{\text{mem}})$，上界是两者之和。

$T_{\text{math}} > T_{\text{mem}}$ 叫**算力受限（compute-bound）**，反过来叫**带宽受限（memory-bandwidth-bound）**。这和后端工程里"CPU 打满还是 IO 打满"是同一件事。

## 2. 显存层次：数据离计算单元有多远

GPU 的计算单元叫 SM（Streaming Multiprocessor），每个 SM 里有张量核心（Tensor Core，专做小块矩阵乘）。数据要从大而慢的存储一层层搬到小而快的存储里才能被计算：

<figure>
<svg viewBox="0 0 640 250" width="100%" xmlns="http://www.w3.org/2000/svg" font-size="13">
<rect x="20" y="20" width="160" height="36" fill="#c00000"/><text x="28" y="43" fill="#fff">寄存器 Registers</text>
<text x="195" y="43">每 SM 256 KB（H100 SXM 共 132 SM）</text>
<rect x="20" y="66" width="220" height="36" fill="#e46c0a"/><text x="28" y="89" fill="#fff">共享内存 / L1（SRAM）</text>
<text x="255" y="89">每 SM 可配到 228 KB，片上，程序可控</text>
<rect x="20" y="112" width="320" height="36" fill="#f0a030"/><text x="28" y="135">L2 缓存</text>
<text x="355" y="135">H100 SXM 50 MB，所有 SM 共享</text>
<rect x="20" y="158" width="460" height="36" fill="#9dc3e6"/><text x="28" y="181">HBM（显存）H100 SXM 80 GB · 3.35 TB/s</text>
<text x="490" y="181">权重和 KV 在这里</text>
<text x="20" y="222">越往上：越小、越快、越靠近 Tensor Core。性能优化 ≈ 让数据在上层被复用，少回 HBM。</text>
<text x="20" y="242">Apple Silicon：没有独立显存，CPU 与 GPU 共用同一块统一内存（unified memory）。</text>
</svg>
<figcaption>H100 SXM 的存储层次（数字来自 NVIDIA Hopper 架构博客与 H100 规格页）。</figcaption>
</figure>

三款硬件的关键数字：

| | H100 SXM | B200（单卡） | Apple M1（本机） |
|---|---|---|---|
| 主存 | 80 GB HBM3 | 180 GB HBM3e | 16 GB 统一内存（CPU/GPU 共用） |
| 主存带宽 | 3.35 TB/s | 8 TB/s | 规格推算约 68 GB/s；实测约 60 GB/s |
| 半精度稠密算力（H100/B200 为 BF16 Tensor Core；M1 为 FP16） | 989 TFLOPS | 约 2,250 TFLOPS（推算） | 实测 FP16 matmul 2.34 TFLOPS |
| FP32 算力 | 67 TFLOPS（非 Tensor Core） | 未在本文核实 | Apple 标称 2.6 TFLOPS |
| FP8 稠密算力 | 1,979 TFLOPS | 4,500 TFLOPS | — |
| 拐点（半精度算力/带宽） | 约 295 FLOP/B | 约 281 FLOP/B | 实测约 39 FLOP/B（FP16 实测值之比） |
| 片上 | 每 SM 228 KB 共享内存，L2 50 MB | 未在本文核实 | — |

数字来源与换算口径：

- H100：[NVIDIA H100 规格页](https://www.nvidia.com/en-us/data-center/h100/)（SXM 列）标的 BF16 1,979 TFLOPS、FP8 3,958 TFLOPS 带星号"with sparsity"（2:4 结构化稀疏），稠密值是一半；FP32 67 TFLOPS 不带星号；显存带宽 3.35 TB/s。拐点 989 ÷ 3.35 ≈ 295。同一规格页的 H100 NVL 列是另一种卡：94 GB、3.9 TB/s、BF16 稠密约 835 TFLOPS（1,671 的一半），拐点约 214；本系列引用 Qwen4 部署论文时用的是 NVL，其余默认 SXM。SM 数、共享内存、L2、寄存器来自 [Hopper 架构深度解析](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。
- B200：[DGX B200 规格页](https://www.nvidia.com/en-us/data-center/dgx-b200/)给的是 8 卡整机：1,440 GB、64 TB/s、FP8 72 PFLOPS（脚注：稀疏口径，稠密为一半）。除以 8 得单卡 180 GB、8 TB/s、FP8 稠密 4.5 PFLOPS；BF16 按 FP8 的一半推算。
- M1：Apple 只公布 GPU 2.6 TFLOPS（FP32）和统一内存架构；Apple 没有公布内存带宽；68 GB/s 是按公开报道的 LPDDR4X-4266、128 位总线推算（4266 MT/s × 16 字节 ≈ 68.3 GB/s），不是官方数字。表里的实测值来自本文第 6 节。

**拐点（ridge point）**这一行最重要：它是"每从显存读 1 字节，至少要做多少次运算才能让计算单元不闲着"。H100 是 295。记住这个数。

## 3. 算术强度

**算术强度（Arithmetic Intensity，记作 $I$）**是一个算子每从显存搬 1 字节做多少次浮点运算：

$$I = \frac{\text{FLOPs}}{\text{搬运字节数}} \quad (\text{FLOP/byte})$$

$I$ 只取决于算子本身和数据类型，和硬件无关。$I$ 小于硬件拐点就是带宽受限，大于就是算力受限。

**例：逐元素加法** `y = x + 1`，`x: [n]` BF16。读 $2n$ 字节、写 $2n$ 字节，做 $n$ 次加法：$I = n / 4n = 0.25$。远低于 295，任何逐元素操作（激活函数、残差加、归一化）都是带宽受限的。

**例：矩阵乘** $X[B, D] \times W[D, F] \to Y[B, F]$，BF16：

- FLOPs $= 2BDF$（每个输出元素是长度 $D$ 的点积，$D$ 次乘 + $D$ 次加）；
- 字节 $= 2(BD + DF + BF)$（读 $X$、读 $W$、写 $Y$）。

$$I = \frac{2BDF}{2(BD + DF + BF)} \approx B \quad (\text{当 } B \ll D, F)$$

推理时 $D, F$ 是模型维度（几千），$B$ 是这一步同时处理的 token 数。所以 **BF16 矩阵乘的算术强度约等于 token 批大小**。在 H100 SXM 上，$B$ 要超过约 295 个 token 才能吃满算力。

- prefill：$B$ = prompt 长度 × 请求数，动辄几千，算力受限；
- decode：$B$ = 并发序列数，常见 1–256（与 [04 篇](04-inference-kv-cache.md) 一致），较小时带宽受限；
- 训练：每步几百万 token，算力受限。

**例：decode 的注意力**。每条序列有自己的 KV 缓存，没有跨序列共享的"权重"。一条序列、上下文 $s$ 个 token、$H$ 个 query 头、$H_{kv}$ 个 KV 头、head_dim $d_h$：FLOPs $\approx 4 H s d_h$（$QK^\top$ 和 $\cdot V$ 各 $2Hsd_h$），读 KV $= 2 \times 2 H_{kv} s d_h$ 字节（K 和 V，BF16）。

$$I_{\text{attn-decode}} = \frac{4 H s d_h}{4 H_{kv} s d_h} = \frac{H}{H_{kv}}$$

Qwen3-8B 是 32/8 = 4 FLOP/B，**和 batch、上下文长度都无关**。加 batch 能让线性层的强度上去，但救不了 decode 注意力。这就是为什么长上下文 decode 的瓶颈落在读 KV 上，也是 GQA（提高 $H/H_{kv}$）、MLA、稀疏注意力（少读 KV）存在的理由（[11](11-kv-compression.md)、[12](12-sparse-attention.md)）。

## 4. Roofline 图（屋顶线模型，Roofline Model）

把上面两条约束画在一张对数坐标图上：横轴算术强度 $I$，纵轴可达 FLOP/s。

$$\text{可达 FLOP/s} = \min(\text{峰值 FLOP/s},\ I \times \text{带宽})$$

左边斜线是带宽屋顶（斜率 = 带宽），右边水平线是算力屋顶，交点就是拐点。任何算子都是图上的一个点，它不可能高于屋顶。

<div class="viz" id="roofline-explorer"></div>
<script src="/llm-fundamentals/assets/05-roofline-explorer.js"></script>

试一试：选 H100 和"decode：线性层"，先预测 B 到多少点会变绿（答案：约 295，拐点），再拖动核对。具体现象：选 H100 和"decode：线性层"，把 B 从 1 拉到 1024，红点沿斜线上升，到 B≈256–512 之间变绿进入平台；换成"decode：注意力读 KV"，B 怎么拉强度都停在 4；换成 M1，拐点只有约 39，B=64 就接近吃满。

## 5. 算 decode 的速度上限

batch=1 时 decode 每生成 1 个 token 要把所有权重读一遍（加上 KV，短上下文时可忽略）。带宽受限下：

$$\text{tok/s 上限} \approx \frac{\text{带宽}}{\text{每 token 读取的字节数}}$$

**Qwen3-8B（BF16）**：按 [config.json](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) 算参数：每层注意力 $4096\times4096\times2 + 4096\times1024\times2 = 41.9$M，MLP $3\times4096\times12288 = 151$M，36 层共 6.95B；输出层 $151936\times4096 = 0.62$B；输入 embedding 0.62B 只按 token 查一行，不需要整块读。每 token 读取约 $(6.95+0.62)\times10^9 \times 2 \approx 15.1$ GB。

| 硬件 | 带宽 | 单用户 decode 上限 |
|---|---|---|
| H100 SXM | 3.35 TB/s | 15.1 GB / 3.35 TB/s = 4.5 ms → 约 222 tok/s |
| B200（DGX 整机 ÷ 8 推算） | 8 TB/s | 1.9 ms → 约 530 tok/s |
| M1（实测约 60 GB/s） | — | 0.25 s → 约 4 tok/s（而且 16 GB 内存放不下 BF16 权重） |

**混合专家（Mixture of Experts，MoE）模型**：只算激活参数。Qwen4-35B-A3B 每 token 激活约 3B 参数，FP8 权重约 3 GB；H100 NVL（94 GB、规格页 3.9 TB/s）上的纯带宽上限超过 1,000 tok/s。[arXiv 2612.17856](https://arxiv.org/abs/2612.17856) 实测单请求 222 tok/s（vLLM，不开 MTP）。差距说明单用户 decode 并没有贴着带宽屋顶跑：这时每步的计算很少，kernel 启动、调度、MoE 路由、注意力等固定开销占了大头（该论文没有逐项拆解，这里不给具体比例）。这类"小 batch 跑不满带宽"的问题，正是下一节 kernel 融合和 CUDA graph 要解决的。

**batch 的作用**：batch=B 时，权重读一次服务 B 个 token，线性层强度 ≈ B，每步时间在 B 小于拐点之前几乎不变，吞吐线性增长；KV 部分的读取量随 B 线性增长，所以长上下文、大 batch 时 KV 读取最终成为主导。[04 篇第 3 节](04-inference-kv-cache.md#3-prefill-decode)的 batch 实验就是这条曲线。

## 6. 在 Mac 上实测

完整文件：[05_roofline.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/05_roofline.py)。核心两段：用大张量拷贝测带宽、用不同大小的矩阵乘测算力。GPU 调用是异步的，计时前后必须 `torch.mps.synchronize()`，否则只量到了"提交命令"的时间。

```python
def bench(fn, iters, trials=3):
    fn(); sync()                         # 预热：首次调用会编译 kernel
    best = float("inf")
    for _ in range(trials):
        t = time.perf_counter()
        for _ in range(iters):
            fn()
        sync()                           # 等 GPU 真正做完
        best = min(best, (time.perf_counter() - t) / iters)
    return best

a = torch.empty(256 * 2**20 // 4, device="mps")   # 256 MiB fp32
t = bench(lambda: b.copy_(a), 20)
copy_bw = 2 * a.numel() * 4 / t                    # 读 + 写

A = torch.randn(M, K, device="mps", dtype=torch.float16)  # [M, K]
B = torch.randn(K, N, device="mps", dtype=torch.float16)  # [K, N]
t = bench(lambda: A @ B, iters)
tflops = 2 * M * K * N / t / 1e12
intensity = 2 * M * K * N / ((M*K + K*N + M*N) * 2)
```

M1（8 核 GPU，16 GB）上的真实输出：

```
[带宽] 256 MiB copy(读+写): 60.4 GB/s   256 MiB sum(只读): 50.0 GB/s
[方阵 matmul] N x N @ N x N
  float16  N=  128  intensity=   42.7 FLOP/B    0.15 TFLOPS  (  0.029 ms)
  float16  N=  256  intensity=   85.3 FLOP/B    1.12 TFLOPS  (  0.030 ms)
  float16  N=  512  intensity=  170.7 FLOP/B    2.05 TFLOPS  (  0.131 ms)
  float16  N= 1024  intensity=  341.3 FLOP/B    2.20 TFLOPS  (  0.974 ms)
  float16  N= 2048  intensity=  682.7 FLOP/B    2.32 TFLOPS  (  7.396 ms)
  float16  N= 4096  intensity= 1365.3 FLOP/B    2.34 TFLOPS  ( 58.737 ms)
[decode 形状] x[B,4096] @ W[4096,4096] (fp16)，B = 一步 decode 的批大小
  B=    1  intensity=    1.0 FLOP/B   0.053 TFLOPS  有效带宽   53.2 GB/s  (   630.6 us)
  B=    4  intensity=    4.0 FLOP/B   0.207 TFLOPS  有效带宽   51.9 GB/s  (   647.3 us)
  B=   16  intensity=   15.9 FLOP/B   0.885 TFLOPS  有效带宽   55.7 GB/s  (   606.6 us)
  B=   64  intensity=   62.1 FLOP/B   1.917 TFLOPS  有效带宽   30.9 GB/s  (  1120.0 us)
  B=  256  intensity=  227.6 FLOP/B   2.187 TFLOPS  有效带宽    9.6 GB/s  (  3927.5 us)
  B= 1024  intensity=  682.7 FLOP/B   2.253 TFLOPS  有效带宽    3.3 GB/s  ( 15248.1 us)
[launch] 16 元素 add_ 每次 4.2 us（≈ 每个 kernel 的固定开销）
[roofline] 实测峰值 fp16 2.34 TFLOPS / 带宽 60.4 GB/s -> 拐点 38.7 FLOP/B
```

<figure><img src="/llm-fundamentals/assets/05-roofline-mac.png" alt="M1 实测 roofline" style="max-width:100%"><figcaption>本机实测 roofline：黑线是屋顶，红三角是 decode 形状的矩阵乘。</figcaption></figure>

怎么读这些数：

- **decode 形状完全符合模型**：B=1、4、16 时耗时都约 0.6 ms，有效带宽约 52–56 GB/s，贴着实测带宽屋顶——这是读 32 MiB 权重的时间，和算多少个 token 无关。B 从 1 到 16，吞吐涨 16 倍而延迟不变。B=64 越过拐点（约 39）后耗时开始随 B 增长，B≥256 时贴着算力屋顶（约 2.2 TFLOPS）。
- **小矩阵达不到屋顶**：N=128 只有 0.15 TFLOPS，远低于强度对应的上限。一次 0.03 ms 的调用里，启动开销和 GPU 没被填满的时间占了大部分。
- **数字受机器负载影响大**：同一台 M1 在后台有其他进程占用 GPU 时，曾测出带宽约 36 GB/s、峰值 1.3 TFLOPS，且 N≥2048 比 N=1024 更慢；空闲时重跑两次，结果稳定在上面的数字。测之前关掉其他占 GPU 的程序，并多跑几次。roofline 是上界，不是预测值。
- 实测拷贝带宽约 60 GB/s，是推算峰值 68 GB/s 的九成左右。

## 7. 屋顶之外：启动开销、融合与 CUDA graph

roofline 假设算子足够大。decode 时每步要跑几百个小 kernel，另一类开销开始主导：

- **kernel 启动开销**：CPU 每发起一次 GPU 计算都有固定成本。本机实测一个 16 元素的 `add_` 约 4–5 µs。一个 40 层模型每层十几个算子，每步 decode 就是几百次启动，加起来可达毫秒级，和 H100 SXM 上 4.5 ms 的带宽下限同一数量级。
- **kernel 融合（fusion）**：把多个逐元素操作（如 RMSNorm → 乘权重 → 激活）合成一个 kernel，中间结果留在寄存器/共享内存里，不回 HBM。它同时减少启动次数和搬运字节，把一串 $I=0.25$ 的算子变成一个。FlashAttention 把整个注意力融合成一个 kernel，是融合思路的极致，见 [06 篇](06-flashattention.md)。
- **CUDA graph**：先把一整步 decode 的几百个 kernel 调用"录制"成一张图，之后每步只需一次提交就能回放，CPU 端开销几乎消失。代价是形状必须固定，所以引擎会为若干个常用批大小各录一张。vLLM 的 [CUDA Graphs 设计文档](https://docs.vllm.ai/en/latest/design/cuda_graphs.html)区分了纯 decode（含投机解码）批和 prefill/混合批，分别捕获"完整图"和"分段图"（注意力等不支持的算子留在图外）；同时 vLLM V1 [默认启用 torch.compile](https://docs.vllm.ai/en/latest/design/torch_compile.html) 做融合，并在开始服务前完成全部编译。

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>用 Nsight Systems（<code>nsys profile</code>）看一步 decode 的 kernel 时间线，量化启动间隙和开/关 CUDA graph 的差别；用 Nsight Compute（<code>ncu</code>）对单个 GEMM 和注意力 kernel 测实际 DRAM 带宽与 Tensor Core 利用率，把点画到 H100 的 roofline 上。</div>

<div class="callout prod"><strong>生产中怎么做：</strong>
<ul>
<li>做容量规划先用 roofline 估：decode 上限 = 带宽 / (激活权重字节 + 平均 KV 读取字节)，prefill 上限 = 算力 / (2 × 激活参数 × token 数)。实测离上限的差距就是优化空间。</li>
<li>decode 的吞吐靠大 batch（连续批处理，07 篇 <a href="/llm-fundamentals/serving-systems/">推理服务系统</a>）把线性层推过拐点；单用户延迟靠 CUDA graph、kernel 融合和投机解码/MTP。</li>
<li>低精度同时作用在两个屋顶上：FP8/FP4 权重让带宽屋顶下的 decode 快一倍以上，FP8/FP4 Tensor Core 让算力屋顶抬高。DeepSeek-V4-Flash 发布的权重即为 FP8（专家为 FP4），Qwen4 部署用 FP8 权重 + NVFP4 KV（<a href="/llm-fundamentals/inference-kv-cache/">04 篇</a>）。</li>
<li>长上下文 decode 的注意力强度是 H/H_kv，与 batch 无关，所以 2025–2026 年的新架构直接从结构上减少 KV 读取（MLA、稀疏注意力、线性注意力混合）。</li>
</ul></div>

## 读论文时怎么定位

性能类论文，先把它的改动放到 roofline 上：

1. **它移动的是点还是屋顶？** 提高算术强度（融合、分块、增大 batch、GQA）是把点往右移；量化、新硬件是抬高屋顶。
2. **它的工作负载在拐点哪一侧？** 对带宽受限的 decode 减少 FLOPs 没有用；对算力受限的 prefill 减少访存也没有用。很多"FLOPs 减少 X%"的论文在 decode 上测不出加速，原因就在这里。
3. **它报告的是什么 batch、什么序列长度、什么硬件？** 同一个 kernel 在 M1（拐点约 39）、H100 SXM（295）、B200（约 281）上的瓶颈可能不同。只在 batch=1 测的结论不能直接搬到高并发服务。
4. **它离屋顶多远？** 好的论文会给出达到的 TFLOPS 或 GB/s 占峰值的百分比；只报"比基线快 2 倍"而基线本身只有峰值 20% 的，要打折看。

## 动手练习

**练习 1：改精度重画。** 在 `05_roofline.py` 的 decode 形状实验里把 `torch.float16` 换成 `torch.float32`。**预期：**理论上 B=1 的耗时翻倍（权重 32 MiB → 64 MiB）；同样 B 下强度减半（$I \approx B/2$）。实测比值在 1.4–2.0 倍之间都算符合（见解答里的负载影响）。

<details markdown="1"><summary>参考解答</summary>带宽受限区的时间 = 字节 / 带宽，字节翻倍所以时间翻倍。强度 $=2BDF/(4(BD+DF+BF))\approx B/2$，进入算力受限所需的 B 也约翻倍。本机复核时 GPU 正被其他进程占用（方阵 4096 只测到 FP16 0.51 TFLOPS，空闲时是 2.34），同一次运行里 B=1：FP16 2.10 ms、FP32 2.87 ms（1.37 倍）；方阵 4096：FP16 0.51、FP32 0.43 TFLOPS。负载下比值偏离 2 倍，说明这时瓶颈已经不全是 HBM 带宽。先关掉占 GPU 的程序再测；空闲机器上应接近 2 倍。</details>

**练习 2：手算强度。** 对 Qwen4-35B-A3B 的一个 QSA 层（16 个 query 头、2 个 KV 头、head_dim 256），算 decode 时读 KV 的算术强度（BF16 KV）。**预期：**精确值 8 FLOP/字节。

<details markdown="1"><summary>参考解答</summary>FLOPs $=4Hsd_h = 4\cdot16\cdot s\cdot256$；字节 $=2\cdot2\cdot H_{kv}sd_h = 4\cdot2\cdot s\cdot256$；比值 $16/2=8$，远低于 295。若 KV 换成 FP8（b=1），字节减半，强度变 16；NVFP4 约 32。降精度是 decode 注意力少数能直接提高强度的手段之一。</details>

**练习 3：估算 B200 的临界 batch。** 用表中数字算 BF16 和 FP8 下线性层进入算力受限所需的 token 数。**预期：**BF16 2,250/8 ≈ 281；FP8 也约 281。

<details markdown="1"><summary>参考解答</summary>BF16：$I\approx B$，临界 $B = 2.25\times10^{15}/8\times10^{12} \approx 281$。FP8：峰值 4.5 PFLOPS → 拐点 562 FLOP/字节；但每元素 1 字节，$I = 2BDF/(BD+DF+BF)\approx 2B$，所以 $2B=562$，B 仍约 281。结论：换 FP8 不改变"多少 token 才吃满算力"，只把两个屋顶同时抬高一倍。</details>

**练习 4：测启动开销对小模型的影响。** 回到 [04 篇](04-inference-kv-cache.md)的 `04_kv_cache.py`：batch=1 每步约 10–14 ms。模型 26.7M 参数（FP32 约 107 MB），按本机约 60 GB/s 算带宽下限。**预期：**带宽下限 107 MB / 60 GB/s ≈ 1.8 ms，剩下约 8–12 ms 是启动与 Python 开销。

<details markdown="1"><summary>参考解答</summary>每层约十几个算子（4 个线性层、注意力里的 cat/repeat/matmul/mask/softmax、MLP、两次归一化、残差），8 层加 embedding/输出约 120–150 次 kernel 启动；按本机 `add_` 实测每次约 4.2 µs，仅 GPU 启动就约 0.5–0.6 ms，其余是 PyTorch 的 Python 分派和 MPS 命令缓冲提交开销。这就是 CUDA graph（一次提交整步）和 torch.compile（减少算子数、去掉 Python 分派）要消掉的部分，见 [06 篇的 torch.compile 实测](06-flashattention.md#torch-compile)。</details>

## 自检：你现在应该能

- 说出 H100 SXM 的 BF16 稠密算力（989 TFLOPS）、带宽（3.35 TB/s）和拐点（约 295 FLOP/字节），并说明规格页上 1,979 为什么要除以 2。
- 写出 $X[B,D]\times W[D,F]$ 的 FLOPs 与字节数，并说明 $I\approx B$ 的条件。
- 解释 decode 注意力的强度为什么是 $H/H_{kv}$，与批大小和上下文长度都无关。
- 不跑代码估出 Qwen3-8B BF16 在 H100 SXM 上单用户 decode 上限约 222 tok/s。
- 说出 kernel 融合和 CUDA graph 各自减少的是哪一类开销（搬运字节 vs 启动次数）。

## 延伸阅读

- Austin et al., *How To Scale Your Model*，第 1 章 *All About Rooflines*：<https://jax-ml.github.io/scaling-book/roofline/>
- NVIDIA H100 规格：<https://www.nvidia.com/en-us/data-center/h100/>
- NVIDIA Hopper 架构深度解析：<https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/>
- NVIDIA DGX B200 规格：<https://www.nvidia.com/en-us/data-center/dgx-b200/>
- Apple M1 发布稿：<https://www.apple.com/newsroom/2020/11/apple-unleashes-m1/>
- vLLM 设计文档 · CUDA Graphs：<https://docs.vllm.ai/en/latest/design/cuda_graphs.html>；torch.compile 集成：<https://docs.vllm.ai/en/latest/design/torch_compile.html>
- *Qwen4-35B-A3B on One H100*，arXiv 2612.17856：<https://arxiv.org/abs/2612.17856>
