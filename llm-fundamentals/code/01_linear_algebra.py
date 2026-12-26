"""01 线性代数速回配套代码。运行：python 01_linear_algebra.py"""
import time
import numpy as np
import torch

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)

print("== 1. 点积与余弦相似度")
a = np.array([1.0, 2.0, 3.0]); b = np.array([2.0, 0.0, 1.0])
dot = a @ b
cos = dot / (np.linalg.norm(a) * np.linalg.norm(b))
print("a·b =", dot, " cos =", round(cos, 4), " 夹角(度) =", round(np.degrees(np.arccos(cos)), 2))

print("== 2. 矩阵乘法 = 一批点积")
X = rng.standard_normal((4, 3))     # X: [4, 3]  4 个 token，每个 3 维
W = rng.standard_normal((3, 2))     # W: [3, 2]
Y = X @ W                           # Y: [4, 2]
print("Y[1,0] =", Y[1, 0], " 等于 X[1]·W[:,0] =", X[1] @ W[:, 0])

print("== 3. 广播")
bias = np.array([10.0, 20.0])       # [2] 广播成 [4, 2]
print("(Y + bias).shape =", (Y + bias).shape)
try:
    Y + np.ones(4)
except ValueError as e:
    print("[4,2] + [4] 报错：", str(e)[:60])
print("[4,2] + [4,1] ->", (Y + np.ones((4, 1))).shape)

print("== 4. 批量矩阵乘与 einsum（注意力打分的形状）")
B, Hh, T, d = 2, 4, 5, 8
q = rng.standard_normal((B, Hh, T, d)); k = rng.standard_normal((B, Hh, T, d))
s1 = q @ k.transpose(0, 1, 3, 2)                 # [B, H, T, T]
s2 = np.einsum("bhqd,bhkd->bhqk", q, k)          # 同上
print("scores shape", s1.shape, " 与 einsum 最大差", np.abs(s1 - s2).max())

print("== 5. softmax：为什么减最大值")
z = np.array([1000.0, 1001.0, 1002.0])
with np.errstate(over="ignore", invalid="ignore"):
    naive = np.exp(z) / np.exp(z).sum()
stable = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
print("朴素:", naive, " 稳定:", stable)
logits = np.array([2.0, 1.0, 0.5, -1.0])
for t in (0.5, 1.0, 2.0):
    p = np.exp((logits - logits.max()) / t); p /= p.sum()
    print(f"温度 {t}: {p}")
print("fp16 最大值", torch.finfo(torch.float16).max, "；exp(11.0) =", torch.exp(torch.tensor(11.0, dtype=torch.float16)).item(),
      "，exp(11.1) =", torch.exp(torch.tensor(11.1, dtype=torch.float16)).item())

print("== 6. 梯度：手算 vs autograd")
# f(w) = (w·x - y)^2，df/dw = 2(w·x - y) x
x = torch.tensor([1.0, 2.0, 3.0]); y = torch.tensor(4.0)
w = torch.tensor([0.5, -0.5, 1.0], requires_grad=True)
f = (w @ x - y) ** 2
f.backward()
print("f =", f.item(), " autograd:", w.grad.tolist(), " 手算:", (2 * (w.detach() @ x - y) * x).tolist())
w2 = w.detach() - 0.01 * w.grad
print("沿负梯度走 0.01 后 f =", ((w2 @ x - y) ** 2).item())

print("== 6b. 对矩阵求梯度：f(W) = 0.5 * ||W x - y||^2，∇_W f = (W x - y) x^T")
torch.manual_seed(0)
Wm = torch.randn(3, 4, requires_grad=True)   # W: [out=3, in=4]（列向量写法）
xv = torch.randn(4)                          # x: [4]
yv = torch.randn(3)                          # y: [3]
fm = 0.5 * ((Wm @ xv - yv) ** 2).sum()
fm.backward()
r = (Wm.detach() @ xv - yv)                  # 残差 r: [3]
manual = torch.outer(r, xv)                  # r x^T: [3, 4]，与 W 同形状
print("grad shape", tuple(Wm.grad.shape), " autograd 与 (Wx-y)x^T 最大差:", (Wm.grad - manual).abs().max().item())
# 行向量写法：一批 B 个样本 X: [B, in]，W: [in, out]，Y = X W；f = 0.5*||XW - Y||^2 -> ∇_W = X^T (XW - Y)
Xb = torch.randn(5, 4); Yb = torch.randn(5, 3)
Wr = torch.randn(4, 3, requires_grad=True)   # W: [in=4, out=3]
(0.5 * ((Xb @ Wr - Yb) ** 2).sum()).backward()
print("行向量批量版 grad shape", tuple(Wr.grad.shape), " 与 X^T(XW-Y) 最大差:",
      (Wr.grad - Xb.T @ (Xb @ Wr.detach() - Yb)).abs().max().item())

print("== 7. matmul FLOPs = 2mnk，实测吞吐")
dev = "mps" if torch.backends.mps.is_available() else "cpu"
m = n = k_ = 4096
A = torch.randn(m, k_, device=dev, dtype=torch.float16); Bm = torch.randn(k_, n, device=dev, dtype=torch.float16)
for _ in range(3): A @ Bm
if dev == "mps": torch.mps.synchronize()
t0 = time.perf_counter(); R = 10
for _ in range(R): A @ Bm
if dev == "mps": torch.mps.synchronize()
dt = (time.perf_counter() - t0) / R
fl = 2 * m * n * k_
print(f"{dev} fp16 {m}x{k_}x{n}: {fl/1e9:.1f} GFLOP，{dt*1e3:.2f} ms，{fl/dt/1e12:.2f} TFLOP/s")

print("== 8. 低秩分解")
U0 = rng.standard_normal((512, 16)); V0 = rng.standard_normal((16, 512))
M = U0 @ V0 + 0.01 * rng.standard_normal((512, 512))   # 近似秩 16
U, S, Vt = np.linalg.svd(M)
print("前 20 个奇异值：", S[:20].round(1))
for r in (4, 16, 64):
    Mr = (U[:, :r] * S[:r]) @ Vt[:r]
    err = np.linalg.norm(M - Mr) / np.linalg.norm(M)
    print(f"秩 {r:>2}: 相对误差 {err:.4f}，参数 {2*512*r} vs 原 {512*512}")
