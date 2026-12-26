---
title: 量化与低精度：FP8、FP4 与权重/激活/KV 量化
desc: 从比特布局到缩放粒度：FP8/MXFP4/NVFP4 怎么存数，离群值为什么决定方案，weight-only 与 W8A8 分别加速 decode 还是 prefill，KV 量化与精度评估；附可运行的误差对比实验。
date: 2026/12/26
---

## 这一篇解决什么问题

[05 篇](05-gpu-performance-model.md)说 decode 的时间约等于"每步读的字节 ÷ 带宽"，prefill 的时间约等于"FLOPs ÷ 峰值算力"。量化（Quantization）同时动这两个分子分母：权重变小，decode 读得少；用 FP8/FP4 Tensor Core 算，prefill 的算力屋顶抬高。代价是数值误差。本篇回答：

- 一个 FP8 / FP4 数在比特层面长什么样，能表示多大、多细的数；
- 缩放因子（scale）为什么要按张量、按通道、按块分别存，离群值（outlier）怎么毁掉粗粒度量化；
- 只量化权重（weight-only，GPTQ/AWQ）和权重+激活都量化（W8A8/FP8）分别让 decode 还是 prefill 变快；
- KV 缓存怎么量化（KIVI、FP8/NVFP4 KV），以及生产里 DeepSeek-V3、Qwen4 实际怎么用；
- 怎么判断量化后的模型"没变坏"。

**读完能做什么：** 看到一个 checkpoint 的 `quantization_config` 能说出它每个权重占几比特、scale 存在哪、在哪种 GPU 上有原生 kernel；估出 INT4 weight-only 对 8B 模型单用户 decode 的提速上限；给一个新量化论文找到它在"格式 × 粒度 × 对象 × 是否需要校准"四个维度里的位置。

**预计用时：** 全篇约 4.5 小时（阅读 2.5 + 动手 2）；两周核心路线只读其中一部分，见 [00 篇路线图](00-overview.md)。

前置：[03 篇 7 节](03-training.md)的浮点格式基础（BF16/FP16/FP8 的指数位与尾数位），[05 篇](05-gpu-performance-model.md)的 roofline。

## 1. 量化是什么：一个整数加一个 scale

量化 = 用少量比特的"码"加一个共享的缩放因子近似原值：

$$\hat{x} = s \cdot \mathrm{round}\!\left(\frac{x}{s}\right), \qquad s = \frac{\max |x_{\text{组}}|}{q_{\max}}$$

- $x$：原始值（FP32/BF16）；$\hat{x}$：反量化（dequantize）后的近似值；
- $q_{\max}$：码能表示的最大幅度，INT8 是 127，INT4 是 7，FP8 E4M3 是 448，FP4 E2M1 是 6；
- $s$：scale，"一组"元素共享一个。组可以是整个张量、一行/一列、或连续 16/32/128 个元素；
- round 对整数格式是四舍五入到整数；对 FP8/FP4 是舍入到该格式能表示的最近值。

这是对称量化（symmetric，零点固定在 0）。非对称量化（asymmetric）多存一个零点 $z$：$\hat{x} = s\cdot q + z$，用组内 min/max 而不是 max|x| 定 scale，KV 缓存量化常用（第 6 节）。

存储代价 = 每元素码位数 + scale 位数 ÷ 组大小。例：INT4、组大小 128、scale 用 FP16 → $4 + 16/128 = 4.125$ 位/元素。

## 2. 格式：比特怎么分

<figure>
<svg viewBox="0 0 660 260" width="100%" xmlns="http://www.w3.org/2000/svg" font-size="12">
<g font-family="monospace">
<text x="0" y="22">BF16</text>
<rect x="80" y="8" width="16" height="20" fill="#c00000"/><rect x="96" y="8" width="128" height="20" fill="#3182ce"/><rect x="224" y="8" width="112" height="20" fill="#38a169"/>
<text x="345" y="22">1+8+7，最大 ≈3.4e38，相对精度 2^-8</text>
<text x="0" y="56">FP16</text>
<rect x="80" y="42" width="16" height="20" fill="#c00000"/><rect x="96" y="42" width="80" height="20" fill="#3182ce"/><rect x="176" y="42" width="160" height="20" fill="#38a169"/>
<text x="345" y="56">1+5+10，最大 65504，相对精度 2^-11</text>
<text x="0" y="90">FP8 E4M3</text>
<rect x="80" y="76" width="16" height="20" fill="#c00000"/><rect x="96" y="76" width="64" height="20" fill="#3182ce"/><rect x="160" y="76" width="48" height="20" fill="#38a169"/>
<text x="345" y="90">1+4+3，最大 448，无 inf，2^-4</text>
<text x="0" y="124">FP8 E5M2</text>
<rect x="80" y="110" width="16" height="20" fill="#c00000"/><rect x="96" y="110" width="80" height="20" fill="#3182ce"/><rect x="176" y="110" width="32" height="20" fill="#38a169"/>
<text x="345" y="124">1+5+2，最大 57344，有 inf，2^-3</text>
<text x="0" y="158">FP4 E2M1</text>
<rect x="80" y="144" width="16" height="20" fill="#c00000"/><rect x="96" y="144" width="32" height="20" fill="#3182ce"/><rect x="128" y="144" width="16" height="20" fill="#38a169"/>
<text x="345" y="158">1+2+1，只有 ±{0,0.5,1,1.5,2,3,4,6}</text>
<text x="0" y="192">E8M0 scale</text>
<rect x="96" y="178" width="128" height="20" fill="#3182ce"/>
<text x="345" y="192">8 位纯指数，值 = 2^(e−127)，MX 格式的 scale</text>
</g>
<text x="0" y="230">红 = 符号位，蓝 = 指数位，绿 = 尾数位；每格 = 1 位（16 像素）。</text>
<text x="0" y="250">指数位决定范围（最大/最小），尾数位决定同一量级内的间距（精度）。</text>
</svg>
<figcaption>图 1：本篇涉及的元素格式与 scale 格式的比特布局。</figcaption>
</figure>

要点：

- **FP8 有两种。** E4M3 精度高一档、范围小（最大 448），用于前向的权重和激活；E5M2 范围大、精度低，传统上用于梯度。E4M3 没有 inf，NaN 只有正负各一个位模式 S.1111.111（指数和尾数全 1），所以超过 448 的值必须先缩放、再饱和截断——直接 cast 会得到 NaN（见第 4 节实测：`torch.tensor(500.).to(torch.float8_e4m3fn)` 得到 nan）。
- **FP4 E2M1 只有 15 个不同值**（+0/−0 算两个编码）。单靠它本身没法表示任何真实张量，必须配一个细粒度 scale。这就是 MX 和 NVFP4 的出发点。
- **MXFP4（OCP Microscaling 规范 v1.0）：** 每 $k=32$ 个 E2M1 元素共享一个 E8M0 scale（纯 2 的幂）。平均 $4 + 8/32 = 4.25$ 位/元素。同一规范还定义 MXFP8（E4M3 或 E5M2 元素）、MXFP6、MXINT8，块大小都是 32、scale 都是 E8M0。
- **NVFP4（NVIDIA Blackwell）：** 每 16 个 E2M1 元素共享一个 **FP8 E4M3** scale，外加一个 FP32 逐张量 scale（两级缩放）。平均 $4 + 8/16 = 4.5$ 位/元素。比 MXFP4 多花 0.25 位，换来两点：块更小（16 vs 32），scale 不限于 2 的幂（E4M3 有 3 位尾数，能贴近真实 amax）。

格式之间的位数、范围对比可以回到 [03 篇的 FP 浏览器](03-training.md)点比特看。

## 3. 粒度：一个 scale 管多少元素

scale 由组内最大值决定。只要组内有一个离群值，它就把 $s$ 撑大，其余元素都被除以一个大数，落到码的最低几档甚至变成 0。粒度越细，离群值"连累"的元素越少，代价是 scale 存得更多。

<div class="viz" id="quant-block"></div>
<script src="/llm-fundamentals/assets/16-block-scaling.js"></script>

试一试：选"INT4 逐张量"，把离群值倍数从 1 拖到 20，预测"普通值被压成 0 的个数"会怎样；再切到"NVFP4（16 一组）"看同样的倍数下有几个块不受影响。（预期：INT4 逐张量从 12/63 涨到 63/63，即全部归零；NVFP4 是 21/63，只有离群值所在的那一块被压扁。）

常见粒度，用 [00 篇](00-overview.md)的行向量约定 $y = xW$、$W:[\text{in},\text{out}]$：

| 粒度 | 一个 scale 管 | 典型用途 |
|---|---|---|
| 逐张量（per-tensor） | 整个 $W$ 或整个 $X$ | 早期 FP8 推理（Hopper 上 Transformer Engine 的默认方式，用前几步的 amax 历史推出 scale） |
| 逐输出通道（per-channel） | $W$ 的一列 `W[:, j]` | INT8 权重 |
| 逐 token（per-token） | $X$ 的一行 `X[t, :]` | INT8/FP8 激活，动态算 |
| 分组 / 块（group / block） | 连续 16、32、128 个元素，或 128×128 块 | INT4 权重（组 128），MXFP4（32），NVFP4（16），DeepSeek-V3 FP8（激活 1×128、权重 128×128） |

**离群值从哪来。** 真实 LLM 的激活里有少数隐藏维度（通道）常年比其他通道大一两个数量级，而且是同一批通道在不同 token 上反复出现。权重的分布更接近高斯，离群值少。所以：

- 激活逐张量量化最危险（一个通道撑大全部 scale）；逐 token 解决不了"同一列很大"，因为离群通道出现在每个 token 里；
- 按块（1×128）会把离群通道限制在它所在的 128 列内；
- 另一类方法把离群值从激活"搬"到权重：SmoothQuant（arXiv 2211.10438） 对每个输入通道乘一个因子 $s_c$，激活除以 $s_c$、权重对应行乘以 $s_c$，乘积 $xW$ 不变。AWQ 用的也是这个等价变换（见第 5 节）。

## 4. 实测：同一个线性层，九种方案

[`16_quantization.py`](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/16_quantization.py) 造一个像真的线性层：$W:[2048, 2048]$，高斯 $\sigma=0.02$，万分之一的元素放大 20 倍；$X:[256, 2048]$，其中 8 个通道（0.4%）放大 50 倍。所有方案都是"量化后再反量化回 FP32"，然后和 FP32 结果比相对误差 $\|\hat{Y}-Y\|/\|Y\|$。FP8 用 PyTorch 的 `torch.float8_e4m3fn` 真实 cast；FP4 没有 dtype，用查表最近值模拟。核心是两个函数：

```python
def fp8_quant(x, dtype=torch.float8_e4m3fn, block=None):
    m = 448.0                                         # E4M3 最大值
    if block is None:                                 # 逐张量
        s = x.abs().amax().clamp(min=1e-12) / m
        return (x / s).to(dtype).float() * s
    br, bc = block; R, C = x.shape                    # x: [R, C]，块 [br, bc]
    xb = x.reshape(R // br, br, C // bc, bc)
    s = xb.abs().amax(dim=(1, 3), keepdim=True) / m   # s: [R/br, 1, C/bc, 1]
    return ((xb / s).to(dtype).float() * s).reshape(R, C)

def nvfp4(x, k=16):                                   # x 沿最后一维每 16 个一组
    xg = x.reshape(-1, k)                             # [N/16, 16]
    g = x.abs().amax() / (6 * 448)                    # 二级：FP32 逐张量 scale
    s_blk = (xg.abs().amax(-1, keepdim=True) / 6 / g).to(torch.float8_e4m3fn).float()
    s = s_blk * g                                     # 一级：每 16 个一个 E4M3 scale
    return (round_e2m1((xg / s).clamp(-6, 6)) * s).reshape(x.shape)
```

在 M1 上（CPU，1.3 秒）的真实输出：

```
== 实验 A：只量化权重 W[2048,2048]，激活保持 FP32 ==
方案                                     位/权重      W 相对误差      Y 相对误差
BF16                                 16.000    1.67e-03    1.66e-03
INT8 逐张量                              8.000    1.52e-01    1.54e-01
INT8 逐输出通道                            8.008    2.30e-02    2.36e-02
FP8 E4M3 逐张量                          8.000    2.64e-02    2.62e-02
FP8 E4M3 128x128 块                    8.002    2.60e-02    2.67e-02
INT4 逐输出通道                            4.008    3.14e-01    3.22e-01
INT4 每 128 一组 (GPTQ/AWQ 常用)           4.125    1.35e-01    1.39e-01
MXFP4 (E2M1, k=32, E8M0)              4.250    1.18e-01    1.19e-01
NVFP4 (E2M1, k=16, E4M3)              4.500    9.47e-02    9.67e-02

== 实验 B：W8A8（权重 FP8 128x128 块 / INT8 逐通道；激活不同粒度）==
INT8 激活逐张量 + INT8 W                        X误差 1.18e-01  普通通道X误差 3.90e-01  Y误差 1.23e-01
INT8 激活逐 token + INT8 W                    X误差 6.45e-02  普通通道X误差 2.13e-01  Y误差 6.94e-02
FP8 激活逐张量 + FP8 W                          X误差 2.62e-02  普通通道X误差 2.65e-02  Y误差 3.74e-02
FP8 激活 1x128 块 + FP8 W (DeepSeek-V3)       X误差 9.39e-03  普通通道X误差 2.60e-02  Y误差 2.84e-02

== FP8 舍入：几个数 cast 成 E4M3 / E5M2 ==
x         ['0.1', '1', '1.1', '3.142', '300', '448', '500', '0.001']
E4M3      ['0.1016', '1', '1.125', '3.25', '288', '448', 'nan', '0.001953']
E5M2      ['0.09375', '1', '1', '3', '320', '448', '512', '0.0009766']
```

读这些数：

- **INT8 逐张量差到 15%，逐通道降到 2.3%。** 万分之一的大权重把全局 scale 撑大 20 倍，是同一个"离群值连累整组"的问题。整数格式的间距是均匀的，对离群值最敏感。
- **FP8 逐张量和 128×128 块几乎一样（2.6%）。** 浮点格式的相对精度在任何量级都约 $2^{-4}$，scale 被撑大只是把数整体挪到更小的指数上，只要不掉进非正规数区就不损失精度。所以对"高斯 + 少量离群值"的权重，FP8 对粒度不敏感；块缩放主要是为了激活里极端的离群通道和 FP8 的 448 上限。
- **4 位方案的排序就是 scale 粒度的排序：** 逐通道 31% → 组 128 13.5% → MXFP4（组 32）11.8% → NVFP4（组 16 + E4M3 scale）9.5%。多花的 0.125–0.5 位都花在 scale 上。
- **激活量化里，整数格式被离群通道毁掉：** INT8 逐张量下，非离群通道的误差 39%；逐 token 也还有 21%，因为离群通道在每个 token 里都在。FP8 在同样情况下只有 2.6%。这是 FP8 能直接做 W8A8、而 INT8 W8A8 需要 SmoothQuant 这类预处理的原因。
- **E4M3 cast 不饱和：** 500 变成 nan。工程里必须先按 amax 算 scale 再 cast，或用带饱和的 cast kernel。

这个实验的权重是合成的，数值只用来比较方案之间的相对顺序，不代表真实模型的精度损失。真实模型的精度要用第 8 节的方法测。

## 5. weight-only 还是 W8A8：分别加速谁

一个线性层 $Y = XW$，$X:[B, \text{in}]$（decode 时 $B$ = 批里的 token 数），$W:[\text{in}, \text{out}]$。按 [05 篇](05-gpu-performance-model.md)的模型：

$$T \approx \max\!\left(\frac{2B\cdot\text{in}\cdot\text{out}}{\text{FLOP/s}},\ \frac{\text{in}\cdot\text{out}\cdot b_W + B(\text{in}+\text{out})\cdot b_X}{\text{带宽}}\right)$$

$b_W$、$b_X$ 是权重、激活每元素字节。

<figure>
<svg viewBox="0 0 640 200" width="100%" xmlns="http://www.w3.org/2000/svg" font-size="12">
<rect x="10" y="10" width="300" height="180" fill="#f4f8fc" stroke="#9dc3e6"/>
<text x="20" y="30" font-weight="bold">weight-only（W4A16，GPTQ/AWQ）</text>
<rect x="20" y="45" width="80" height="26" fill="#e46c0a"/><text x="26" y="62" fill="#fff">W INT4 显存</text>
<text x="105" y="62">→ 读 0.5 字节/权重</text>
<rect x="20" y="85" width="80" height="26" fill="#f0a030"/><text x="26" y="102">反量化</text>
<text x="105" y="102">→ 在 SRAM/寄存器里变回 BF16</text>
<rect x="20" y="125" width="80" height="26" fill="#9dc3e6"/><text x="26" y="142">BF16 GEMM</text>
<text x="105" y="142">→ 算力屋顶不变</text>
<text x="20" y="178">decode（带宽受限）：快约 3.9×；prefill：不快甚至更慢</text>
<rect x="330" y="10" width="300" height="180" fill="#fdf6ee" stroke="#f0a030"/>
<text x="340" y="30" font-weight="bold">W8A8（FP8 权重 + FP8 激活）</text>
<rect x="340" y="45" width="80" height="26" fill="#e46c0a"/><text x="346" y="62" fill="#fff">W FP8 显存</text>
<text x="425" y="62">→ 读 1 字节/权重</text>
<rect x="340" y="85" width="80" height="26" fill="#f0a030"/><text x="346" y="102">X 量化</text>
<text x="425" y="102">→ 在线算 amax，转 FP8</text>
<rect x="340" y="125" width="80" height="26" fill="#9dc3e6"/><text x="346" y="142">FP8 GEMM</text>
<text x="425" y="142">→ Tensor Core 算力 ×2</text>
<text x="340" y="178">decode：快约 2×；prefill：算力受限部分快约 2×</text>
</svg>
<figcaption>图 2：两类量化在数据通路上的差别。倍数是相对 BF16 的理论上限，未计反量化/量化的额外开销。</figcaption>
</figure>

**算一下。** 一个 8B 稠密模型（权重约 8e9 个），H100 SXM（3.35 TB/s；NVL 为 3.9 TB/s，见 05 篇；BF16 稠密 989 TFLOPS、FP8 稠密 1,979 TFLOPS，数字见 [05 篇](05-gpu-performance-model.md)）：

| 方案 | 每步读权重 | 单用户 decode 带宽下限 | prefill 算力屋顶 |
|---|---|---|---|
| BF16 | 16 GB | 16e9 / 3.35e12 ≈ 4.8 ms | 989 TFLOPS |
| FP8 W8A8 | 8 GB | ≈ 2.4 ms | 1,979 TFLOPS |
| INT4 组 128（4.125 位） | 4.1 GB | ≈ 1.2 ms | 989 TFLOPS（BF16 算） |

- **weight-only 只降字节，不降 FLOPs。** decode 在小批大小下带宽受限，所以 INT4 权重让单用户 decode 上限快约 3.9 倍。prefill 算力受限，权重读得少没用，反量化还要额外的指令，所以 prefill 往往不快或略慢。批大小越大，decode 越接近拐点，weight-only 的优势越小。
- **W8A8 FP8 两头都降。** 字节减半（decode 约 2 倍），FP8 Tensor Core 的峰值是 BF16 的 2 倍（prefill 约 2 倍）。代价是每次前向要在线量化激活。
- **W4A4（NVFP4/MXFP4 权重 + 激活）** 只在 Blackwell 这类有 FP4 Tensor Core 的硬件上能把 FP4 算力用起来。在 Hopper 上没有 FP4 Tensor Core，FP4 只能当存储格式（读进来再转成 FP8/BF16 算）。

**GPTQ 和 AWQ 在做什么。** 两者都是训练后量化（Post-Training Quantization，PTQ），只需几百条校准样本，不改训练：

- GPTQ（arXiv 2210.17323）：逐列量化权重，每量化一列，用校准数据算出的二阶信息（输入的协方差 $X^\top X$ 的逆）把这一列的误差补偿到还没量化的列上。论文报告约 4 个 GPU 小时把 175B 模型量化到 3–4 位，精度损失可忽略。
- AWQ（arXiv 2306.00978）：观察到只保护约 1% 的"重要"权重通道就能大幅降低误差，而哪些通道重要要看**激活**的幅度，不是权重的幅度。它不保留混合精度，而是用第 3 节的等价变换给重要输入通道乘一个因子再量化，让这些通道的相对误差变小。

两者产出的都是"INT4 码 + 每组 scale（+零点）"，推理时由 Marlin 这类 kernel 在 GEMM 内部反量化。

## 6. KV 缓存量化

KV 缓存每 token 的字节数是 $L_{\text{attn}} \times 2 \times H_{kv} \times d_h \times b$（推导见 [04 篇](04-inference-kv-cache.md#kv-bytes-per-token)）。$b$ 从 2（BF16）降到 1（FP8）或约 0.56（NVFP4，4.5 位），能装的 token 数相应翻倍。decode 读 KV 是带宽受限的，所以读得少也直接省时间（在 kernel 能跑满带宽的前提下）。

KV 和权重量化的区别：KV 是推理时动态产生的，只能在线量化，不能做 GPTQ 那样的离线校准；量化误差直接作用在注意力分数 $qK^\top$ 上，再经过 softmax 放大。

**KIVI（arXiv 2402.02750）的观察：** K 缓存要**逐通道**量化（沿 token 方向分组，每个 $d_h$ 通道一个 scale），V 缓存要**逐 token** 量化。原因是 K 里有固定的离群通道（和第 3 节的激活离群值同源），逐 token 量化会让离群通道撑大每个 token 的 scale；V 没有这个结构，而且注意力输出是 V 的按 token 加权和，逐 token 量化误差不会累积到某个通道上。KIVI 据此做了不需要调参的 2 位 KV 量化：K 逐通道分组、V 逐 token，最近一小段 token 保持全精度（逐通道分组要攒够一组 token 才能量化）。

`16_quantization.py` 实验 C 造了一个 $K:[1024, 128]$，4 个通道放大 15 倍、4 个通道带偏移，用非对称（min/max）量化，看注意力分布的 KL 和输出误差：

```
== 实验 C：KV 缓存 INT2/INT4，K 有固定离群通道 ==
INT4 K 逐 token  + V 逐 token：K误差 0.223  注意力KL 4.23e-01  输出误差 0.683
INT4 K 逐通道      + V 逐 token：K误差 0.119  注意力KL 5.59e-02  输出误差 0.224
INT2 K 逐 token  + V 逐 token：K误差 1.166  注意力KL 7.43e+00  输出误差 3.251
INT2 K 逐通道      + V 逐 token：K误差 0.598  注意力KL 1.24e+00  输出误差 1.294
INT2 KIVI式(K逐通道/32token一组, 最近128全精度)：K误差 0.355  注意力KL 3.06e-01  输出误差 0.783
```

INT4 下逐通道比逐 token 的注意力 KL 小 7.6 倍。INT2 在这个合成例子里仍然很差——这个 $K$ 的离群通道放大了 15 倍、softmax 很尖，比真实模型苛刻；KIVI 论文里的真实模型结果要好得多。这里只用来对比粒度。

**生产里的 KV 精度。** vLLM 的 `kv_cache_dtype` 支持 `fp8_e4m3`、`fp8_e5m2` 等选项（见 vLLM 文档 Quantized KV Cache），Blackwell 上还有 NVFP4 KV。Qwen4-35B-A3B 单卡 H100 部署分析（arXiv 2612.17856）实测：NVFP4、FP8、BF16 三种 KV 的 vLLM decode 吞吐只差几个百分点，NVFP4 池能装 BF16 的 2.1 倍 token，但 NVFP4 的 prefill 比 FP8 慢 5–9%。原因是 Hopper 没有 FP4 Tensor Core，该报告引用的另一项测量显示 FlashInfer 的 NVFP4 KV 路径在 H200 上只跑到 HBM 带宽的 10–19%。结论：在 Hopper 上 KV 精度主要是**容量**选择，不是速度选择。MLA（多头潜在注意力，Multi-head Latent Attention：每个 token 只缓存一个低维潜在向量，用时再投影回各头的 K/V）这类结构性 KV 压缩见 [11 篇](11-kv-compression.md)，两者可以叠加。

## 7. 训练也能用 FP8：DeepSeek-V3 的细粒度方案

推理量化是训练后做的；DeepSeek-V3（arXiv 2412.19437，3.3 节）在**预训练**中就用 FP8 做大部分 GEMM（矩阵乘）。它是一个 671B 总参数、每 token 激活 37B 的 MoE 模型，在 2048 张 H800 上用流水线、专家和数据并行训练（并行方式见 [08 篇](08-distributed-training.md)第 9 节）。几个关键设计（均来自报告原文）：

- **细粒度 scale：** 激活按 1×128 的 tile（每个 token 每 128 个通道）一个 scale，权重按 128×128 的块（每 128 个输入通道 × 128 个输出通道）一个 scale。scale 在线根据当前 tile 的 max|x| 计算，不用前几步的 amax 历史。目的是让 scale 适应局部的离群值。
- **提升累加精度：** H800 的 FP8 GEMM 在 Tensor Core 内部累加精度有限，DeepSeek-V3 每累加 $N_C = 128$ 个元素（4 次 WGMMA）就把部分和搬到 CUDA Core 上用 FP32 累加，同时乘上 scale。
- **全部用 E4M3：** 不再用"前向 E4M3、反向 E5M2"的混合，因为细粒度 scale 已经解决了范围问题，于是选精度更高的 E4M3。
- **哪些不用 FP8：** 嵌入层、输出头、MoE 门控（混合专家模型里给每个 token 选专家的小线性层，见 [09 篇](09-mixture-of-experts.md)）、归一化和注意力算子保持 BF16/FP32；主权重、梯度和优化器状态用更高精度存。
- **反向需要转置的麻烦：** 前向激活按 1×128 存，反向需要 128×1，所以要反量化、转置、再量化。报告据此建议未来硬件支持直接对共享内存里的矩阵做转置读取。

Blackwell 的 MXFP8 就是把同一个思路做进了硬件：块大小 32、scale 为 E8M0，由 Tensor Core 直接支持。

<div class="callout prod"><strong>生产中怎么做：</strong>
<ul>
<li><strong>发布即低精度。</strong>DeepSeek-V3 系列以 128×128 块缩放的 FP8 权重发布；Qwen4-35B-A3B 的 FP8 checkpoint 中 GPU 常驻权重 39.7 GB，vLLM 的官方部署配方默认用 NVFP4 KV（arXiv 2612.17856）。拿到这类 checkpoint 时，<code>config.json</code> 的 <code>quantization_config</code> 会写明格式和块大小，例如 DeepSeek-V3 的 <a href="https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json">config.json</a> 是 <code>"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [128, 128]</code>。</li>
<li><strong>Hopper：</strong>FP8 W8A8 是默认首选（精度损失通常在评测噪声内，prefill 和 decode 都快）；低并发、显存紧张时用 INT4 weight-only（AWQ/GPTQ + Marlin kernel）。</li>
<li><strong>Blackwell：</strong>NVFP4/MXFP4 有原生 Tensor Core，W4A4 才真正能提 prefill 算力；NVIDIA 的 NVFP4 介绍文章报告 DeepSeek-R1-0528 上 NVFP4 相对 FP8 的精度下降在 1% 以内。</li>
<li><strong>KV：</strong>FP8 KV 基本是默认；是否上 NVFP4 KV 看并发是否卡在 KV 池容量上。</li>
<li><strong>不量化的部分：</strong>嵌入、输出头（lm_head）、路由器/门控、归一化通常保持 BF16。MoE 模型的专家权重占绝大多数参数，是量化收益最大的地方。</li>
</ul></div>

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>在 H100 上用 vLLM 对同一 8B 模型比较 BF16、FP8（W8A8）、AWQ INT4 的 TTFT、TPOT 和 batch=1/64 的吞吐，验证第 5 节的表；用 <code>lm_eval</code> 测三者在 GSM8K、MMLU 上的分差。</div>

## 8. 怎么评估量化损失

量化是"有损压缩"，要用可复现的数字证明没坏，步骤从便宜到贵：

1. **算子级：** 对每个线性层算 $\|\hat{Y}-Y\|/\|Y\|$（第 4 节的指标）或输出的余弦相似度。用来挑出最敏感的层（通常是第一层、最后几层、MoE 门控），决定哪些层保留高精度。
2. **logits 级：** 在一个固定的文本集上逐 token 比较原模型和量化模型的输出分布，算平均 KL 散度 $\mathrm{KL}(p_{\text{原}} \| p_{\text{量}})$ 和 top-1 一致率。KL 比准确率灵敏得多、方差小，适合做回归门禁。
3. **困惑度（Perplexity，PPL）：** 在 WikiText 之类语料上算 $\exp(\text{平均交叉熵})$。PPL 上升 0.1 级别通常可接受，但 PPL 对长尾能力（数学、代码、长上下文）不敏感。
4. **下游任务：** 用 lm-evaluation-harness 跑 GSM8K、MMLU、HumanEval 等，加上长上下文（RULER）和你自己业务的评测集。注意每个基准有几个百分点的采样噪声，判断差异要看多次运行或置信区间。具体方法见 [17 篇](17-profiling-debugging-eval.md)。

经验规则：FP8 W8A8 在算子级误差约 2–3%（第 4 节）时，下游分数一般不可区分；4 位权重要检查推理类任务（数学、代码），这类任务的错误会沿长链推理累积。

## 读论文时怎么定位

量化论文可以按四个维度定位：

1. **格式：** INT 还是 FP，几位，scale 用什么格式（FP16 / E8M0 / E4M3）。
2. **粒度：** 逐张量 / 通道 / token / 组，组多大。组越小精度越好、scale 开销越大、kernel 越难写。
3. **对象：** 权重、激活、KV、梯度、优化器状态中的哪些。只量化权重 → 帮 decode；量化激活 → 才可能用低精度 Tensor Core 帮 prefill。
4. **代价：** 是否要校准数据（GPTQ/AWQ 要）、是否要重新训练（量化感知训练 QAT 要），是否有 vLLM/SGLang/TensorRT-LLM 的现成 kernel。

判断离生产多远：只报 PPL 不报推理任务的要打折；只报"模型大小减少 X 倍"不报 TPOT/吞吐的，要问反量化开销；依赖目标硬件没有的数据类型（例如在 Hopper 上谈 FP4 算力）的，要区分"存储收益"和"计算收益"。

## 动手练习

**练习 1：E4M3 的舍入。** 不跑代码，算 3.14159 和 300 在 FP8 E4M3 下的值。**预期：**（精确值）3.25 和 288（与第 4 节输出一致）。

<details markdown="1"><summary>参考解答</summary>

E4M3 有 3 位尾数，每个 2 的幂区间分 8 档。3.14159 在 [2, 4) 内，间距 $2/8 = 0.25$，可选 3.0 或 3.25，3.14159 离 3.25 更近（0.108 &lt; 0.142）。300 在 [256, 512) 内，间距 32，可选 288 或 320，300 离 288 更近。

</details>

**练习 2：组大小扫描。** 对第 4 节的同一个 $W$，INT4 对称量化，组大小取 16、32、64、128、256、512、2048（=逐通道），记录相对误差和平均位数（FP16 scale）。**预期：**误差随组大小单调上升，组 128 为 0.135（±0.005），组 2048 为 0.314（±0.005）；组 32（4.5 位）误差约 0.10，比同为 4.5 位的 NVFP4（0.095）略差。

<details markdown="1"><summary>参考解答</summary>

代码：[solutions/16_ex2.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/solutions/16_ex2.py)。真实输出：

```
组大小    位/权重(含FP16 scale)      W相对误差
    16                5.000     0.0867
    32                4.500     0.1012
    64                4.250     0.1168
   128                4.125     0.1354
   256                4.062     0.1597
   512                4.031     0.1935
  2048                4.008     0.3138
```

组 32 + FP16 scale 和 NVFP4 都是 4.5 位，NVFP4 用更小的组（16）和更便宜的 scale（8 位 E4M3）赢了一点；E2M1 的非均匀间距（0.5 到 6）对近高斯分布也比均匀的 INT4 略好。

</details>

**练习 3：decode 提速估算。** Qwen4-35B-A3B 每 token 激活约 3B 参数。假设 decode 只读激活的专家和共享部分，单用户、H100 SXM（3.35 TB/s），分别按 BF16、FP8、INT4（4.125 位）权重算每步读权重的带宽下限。**预期：**约 1.8 ms、0.9 ms、0.46 ms（±10%）。再说明为什么高并发下这个比例不成立。

<details markdown="1"><summary>参考解答</summary>

3e9 × 2 B = 6 GB → 6e9 / 3.35e12 ≈ 1.79 ms；FP8 3 GB → 0.90 ms；INT4 3e9 × 4.125/8 ≈ 1.55 GB → 0.46 ms。高并发时不同请求路由到不同专家，一步读到的专家数接近全部 256 个，读权重的字节接近整个模型；同时批大小变大，线性层强度上升，逐渐向算力受限移动，weight-only 的优势缩小，FP8 W8A8 的算力优势变得重要。

</details>

**练习 4：KV 粒度。** 在 `16_quantization.py` 实验 C 里把 `K[:, :4] += 5` 和离群通道放大都删掉（K 变成纯高斯），重跑 INT4 两行。**预期：**两者的注意力 KL 落到同一数量级（本机实测逐 token 4.70e-03、逐通道 7.95e-03，逐通道反而略差），说明 KIVI 的结论来自 K 的离群通道结构，不是普遍规律。

<details markdown="1"><summary>参考解答</summary>

纯高斯的 K 各通道统计相同，按哪个方向分组 scale 都差不多；逐通道分组在 1024 个 token 上取 min/max，范围比逐 token（128 个元素）略宽，所以逐通道略差。真实输出（INT4 两行）：

```
INT4 K 逐 token  + V 逐 token：K误差 0.099  注意力KL 4.70e-03  输出误差 0.167
INT4 K 逐通道      + V 逐 token：K误差 0.124  注意力KL 7.95e-03  输出误差 0.195
```

</details>

## 自检：你现在应该能

- 写出 FP8 E4M3、E5M2、FP4 E2M1 的位分配和最大值（448、57344、6），并说出 MXFP4（32 一组、E8M0）和 NVFP4（16 一组、E4M3 + FP32 张量 scale）的平均位数（4.25、4.5）。
- 解释为什么 INT8 逐张量量化对离群值敏感而 FP8 逐张量不太敏感，并引用第 4 节的数（15% vs 2.6%）。
- 对一个给定模型和 GPU，算出 BF16 / FP8 / INT4 weight-only 的单用户 decode 带宽下限，并说出哪种方案能加速 prefill。
- 说出 KIVI 对 K 和 V 分别用什么粒度量化，以及原因。
- 说出 DeepSeek-V3 FP8 训练里激活和权重的 scale 粒度（1×128、128×128）和累加提升间隔（128 个元素）。

## 延伸阅读

- OCP Microscaling Formats (MX) v1.0 规范：<https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf>
- NVIDIA，*Introducing NVFP4 for Efficient and Accurate Low-Precision Inference*：<https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/>
- DeepSeek-V3 技术报告（3.3 节 FP8 训练），arXiv 2412.19437：<https://arxiv.org/abs/2412.19437>
- GPTQ，arXiv 2210.17323：<https://arxiv.org/abs/2210.17323>
- AWQ，arXiv 2306.00978：<https://arxiv.org/abs/2306.00978>
- KIVI，arXiv 2402.02750：<https://arxiv.org/abs/2402.02750>
- *Qwen4-35B-A3B on One H100*，arXiv 2612.17856：<https://arxiv.org/abs/2612.17856>
