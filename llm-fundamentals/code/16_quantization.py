"""16 量化与低精度：在一个带离群值的"像真的"线性层上比较各种量化方案的误差。

运行：python 16_quantization.py      （CPU 即可，约 10–30 秒；结果写到 ./out/16_quant_results.csv）
只依赖 torch + numpy。FP8 用 torch.float8_e4m3fn / float8_e5m2 做真实的舍入（转过去再转回来）；
FP4(E2M1) 没有 torch dtype，用查表最近值舍入模拟。
"""
import os, csv, math
import torch

torch.manual_seed(0)
OUT = os.path.join(os.getcwd(), "out"); os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- 1. 造一个"像真的"线性层
# 真实 LLM 的特点：权重近似高斯、少数大值；激活有少量"离群通道"（某几个 hidden 维度常年比别的大几十倍）。
T, D_in, D_out = 256, 2048, 2048          # T 个 token，W: [in, out]（行向量写法 y = x W）
W = torch.randn(D_in, D_out) * 0.02        # W: [D_in, D_out]
W[torch.rand_like(W) < 1e-4] *= 20         # 万分之一的权重放大 20 倍：权重的长尾
X = torch.randn(T, D_in)                   # X: [T, D_in]
outlier_ch = torch.randperm(D_in)[:8]      # 8 个离群通道（≈0.4%）
X[:, outlier_ch] *= 50                     # 量级比其他通道大 50 倍
Y_ref = X @ W                              # Y: [T, D_out]，FP32 参考

def rel_err(a, ref):                       # 相对 Frobenius 误差
    return ((a - ref).norm() / ref.norm()).item()

# ---------------------------------------------------------------- 2. 各种量化函数（都是"量化再反量化"，返回 FP32）
def int_quant(x, bits, dim=None, group=None):
    """对称整数量化。dim=None: 逐张量；dim=k: 沿该维求 amax（每行/每列一个 scale）；group: 沿最后一维每 group 个一组。"""
    qmax = 2 ** (bits - 1) - 1
    if group is not None:
        shp = x.shape; xg = x.reshape(*shp[:-1], shp[-1] // group, group)
        s = xg.abs().amax(-1, keepdim=True).clamp(min=1e-12) / qmax
        return (torch.round(xg / s).clamp(-qmax, qmax) * s).reshape(shp)
    amax = x.abs().amax() if dim is None else x.abs().amax(dim=dim, keepdim=True)
    s = amax.clamp(min=1e-12) / qmax
    return torch.round(x / s).clamp(-qmax, qmax) * s

FP8_MAX = {torch.float8_e4m3fn: 448.0, torch.float8_e5m2: 57344.0}
def fp8_quant(x, dtype=torch.float8_e4m3fn, block=None):
    """FP8：先乘 scale 把 amax 对齐到格式最大值，再真的 cast 成 float8 再 cast 回来。
    block=None 逐张量；block=(br, bc) 每个 br×bc 块一个 scale（DeepSeek-V3：激活 1×128，权重 128×128）。"""
    m = FP8_MAX[dtype]
    if block is None:
        s = x.abs().amax().clamp(min=1e-12) / m
        return (x / s).to(dtype).float() * s
    br, bc = block; R, C = x.shape
    xb = x.reshape(R // br, br, C // bc, bc)
    s = xb.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-12) / m
    return ((xb / s).to(dtype).float() * s).reshape(R, C)

E2M1 = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])          # FP4 E2M1 的全部非负值
def round_e2m1(x):                                                  # 最近值舍入（并列时取较小值，近似 RNE）
    idx = (x.abs().unsqueeze(-1) - E2M1).abs().argmin(-1)
    return torch.sign(x) * E2M1[idx]

def mxfp4(x, k=32):
    """OCP MXFP4：每 k=32 个元素共享一个 E8M0（纯 2 的幂）scale；scale = 2^(floor(log2 amax) - 2)，2 是 E2M1 的最大指数。"""
    shp = x.shape; xg = x.reshape(-1, k)
    amax = xg.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    s = torch.pow(2.0, torch.floor(torch.log2(amax)) - 2)
    return (round_e2m1((xg / s).clamp(-6, 6)) * s).reshape(shp)

def nvfp4(x, k=16):
    """NVIDIA NVFP4：每 16 个元素一个 FP8 E4M3 scale（≈amax/6），外加一个 FP32 逐张量 scale。"""
    shp = x.shape; xg = x.reshape(-1, k)
    g = x.abs().amax().clamp(min=1e-30) / (6 * 448)                  # 二级：FP32 逐张量
    s_blk = (xg.abs().amax(-1, keepdim=True) / 6 / g).to(torch.float8_e4m3fn).float().clamp(min=2**-9)
    s = s_blk * g
    return (round_e2m1((xg / s).clamp(-6, 6)) * s).reshape(shp)

# ---------------------------------------------------------------- 3. 实验 A：只量化权重（weight-only）
rows = []
print("== 实验 A：只量化权重 W[2048,2048]，激活保持 FP32 ==")
print(f"{'方案':34s} {'位/权重':>8s} {'W 相对误差':>11s} {'Y 相对误差':>11s}")
schemes = [
    ("BF16", 16, lambda w: w.bfloat16().float()),
    ("INT8 逐张量", 8, lambda w: int_quant(w, 8)),
    ("INT8 逐输出通道", 8 + 16 / D_in, lambda w: int_quant(w, 8, dim=0)),
    ("FP8 E4M3 逐张量", 8, lambda w: fp8_quant(w)),
    ("FP8 E4M3 128x128 块", 8 + 32 / 128**2, lambda w: fp8_quant(w, block=(128, 128))),
    ("INT4 逐输出通道", 4 + 16 / D_in, lambda w: int_quant(w, 4, dim=0)),
    ("INT4 每 128 一组 (GPTQ/AWQ 常用)", 4 + 16 / 128, lambda w: int_quant(w.T, 4, group=128).T),
    ("MXFP4 (E2M1, k=32, E8M0)", 4 + 8 / 32, lambda w: mxfp4(w.T.contiguous()).T),
    ("NVFP4 (E2M1, k=16, E4M3)", 4 + 8 / 16, lambda w: nvfp4(w.T.contiguous()).T),
]
for name, bits, f in schemes:
    Wq = f(W); ew, ey = rel_err(Wq, W), rel_err(X @ Wq, Y_ref)
    print(f"{name:34s} {bits:8.3f} {ew:11.2e} {ey:11.2e}")
    rows.append(("A_weight_only", name, bits, ew, ey))

# ---------------------------------------------------------------- 4. 实验 B：权重+激活都量化（W8A8），看离群通道
print("\n== 实验 B：W8A8（权重 FP8 128x128 块 / INT8 逐通道；激活不同粒度）==")
Wq8 = fp8_quant(W, block=(128, 128)); Wi8 = int_quant(W, 8, dim=0)
cases = [
    ("INT8 激活逐张量 + INT8 W", lambda x: int_quant(x, 8), Wi8),
    ("INT8 激活逐 token + INT8 W", lambda x: int_quant(x, 8, dim=1), Wi8),
    ("FP8 激活逐张量 + FP8 W", lambda x: fp8_quant(x), Wq8),
    ("FP8 激活 1x128 块 + FP8 W (DeepSeek-V3)", lambda x: fp8_quant(x, block=(1, 128)), Wq8),
]
for name, fa, Wq in cases:
    Xq = fa(X); ex, ey = rel_err(Xq, X), rel_err(Xq @ Wq, Y_ref)
    # 非离群通道上的激活误差：逐张量 scale 被离群通道撑大后，普通通道被"压扁"
    mask = torch.ones(D_in, dtype=torch.bool); mask[outlier_ch] = False
    en = rel_err(Xq[:, mask], X[:, mask])
    print(f"{name:42s} X误差 {ex:.2e}  普通通道X误差 {en:.2e}  Y误差 {ey:.2e}")
    rows.append(("B_w8a8", name, 8, ex, ey))

# ---------------------------------------------------------------- 5. 实验 C：KV 缓存量化（KIVI 的观察）
print("\n== 实验 C：KV 缓存 INT2/INT4，K 有固定离群通道 ==")
Tk, dh = 1024, 128
K = torch.randn(Tk, dh); K[:, torch.randperm(dh)[:4]] *= 15    # K：少数通道整体偏大（RoPE 前后都常见）
K[:, :4] += 5                                                  # 有的通道还带偏移
V = torch.randn(Tk, dh)
q = torch.randn(dh) * 1.0
def attn(qv, Kc, Vc):
    p = torch.softmax(Kc @ qv / math.sqrt(dh), 0); return p @ Vc, p
o_ref, p_ref = attn(q, K, V)
def asym(x, bits, dim):                                       # 非对称（min/max）量化，KIVI 用的就是这种
    lo, hi = x.amin(dim, keepdim=True), x.amax(dim, keepdim=True)
    s = ((hi - lo) / (2 ** bits - 1)).clamp(min=1e-12)
    return torch.round((x - lo) / s) * s + lo
for bits in (4, 2):
    for kname, kd in (("K 逐 token", 1), ("K 逐通道", 0)):
        Kq = asym(K, bits, kd); Vq = asym(V, bits, 1)        # V 一律逐 token
        o, p = attn(q, Kq, Vq)
        kl = (p_ref * (p_ref.clamp_min(1e-30).log() - p.clamp_min(1e-30).log())).sum().item()
        print(f"INT{bits} {kname:10s} + V 逐 token：K误差 {rel_err(Kq,K):.3f}  注意力KL {kl:.2e}  输出误差 {rel_err(o,o_ref):.3f}")
        rows.append(("C_kv", f"INT{bits} {kname}", bits, rel_err(Kq, K), rel_err(o, o_ref)))
# KIVI 的完整做法：K 逐通道、但每 G=32 个 token 一组算 min/max；最近 R=128 个 token 保留全精度（残差窗口）
G, Rw = 32, 128
Kq = torch.cat([torch.cat([asym(K[i:i + G], 2, 0) for i in range(0, Tk - Rw, G)]), K[Tk - Rw:]])
Vq = torch.cat([asym(V[:Tk - Rw], 2, 1), V[Tk - Rw:]])
o, p = attn(q, Kq, Vq)
kl = (p_ref * (p_ref.clamp_min(1e-30).log() - p.clamp_min(1e-30).log())).sum().item()
print(f"INT2 KIVI式(K逐通道/32token一组, 最近128全精度)：K误差 {rel_err(Kq,K):.3f}  注意力KL {kl:.2e}  输出误差 {rel_err(o,o_ref):.3f}")
rows.append(("C_kv", "INT2 KIVI-style", 2, rel_err(Kq, K), rel_err(o, o_ref)))

# ---------------------------------------------------------------- 6. FP8 舍入细节
print("\n== FP8 舍入：几个数 cast 成 E4M3 / E5M2 ==")
xs = torch.tensor([0.1, 1.0, 1.1, 3.14159, 300., 448., 500., 1e-3])
print("x        ", [f"{v:.4g}" for v in xs.tolist()])
print("E4M3     ", [f"{v:.4g}" for v in xs.to(torch.float8_e4m3fn).float().tolist()])
print("E5M2     ", [f"{v:.4g}" for v in xs.to(torch.float8_e5m2).float().tolist()])

with open(os.path.join(OUT, "16_quant_results.csv"), "w", newline="") as fh:
    csv.writer(fh).writerows([("exp", "scheme", "bits", "err_in", "err_out")] + rows)
print("\n写出", os.path.join(OUT, "16_quant_results.csv"))
