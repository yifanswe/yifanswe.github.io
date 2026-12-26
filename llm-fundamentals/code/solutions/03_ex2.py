"""03 练习 2：线性层 + GELU（精确 erf 版） 的手写反向 vs autograd。用法：python solutions/03_ex2.py"""
import math, torch, torch.nn.functional as F
torch.manual_seed(0)
B, D, Hd, V = 4, 8, 16, 10
x = torch.randn(B, D, dtype=torch.float64)                  # [B, D]
W1 = torch.randn(D, Hd, dtype=torch.float64) * 0.3          # [D, Hd]
W2 = torch.randn(Hd, V, dtype=torch.float64) * 0.3          # [Hd, V]
y = torch.randint(0, V, (B,))
# 前向
u = x @ W1                                                  # [B, Hd]  GELU 输入（要存给反向）
Phi = 0.5 * (1 + torch.erf(u / math.sqrt(2)))               # 标准正态 CDF
a = u * Phi                                                 # GELU(u) = u·Φ(u)   [B, Hd]
z = a @ W2                                                  # [B, V]
p = z.softmax(-1)
# 反向
dz = p.clone(); dz[torch.arange(B), y] -= 1; dz /= B        # [B, V]
dW2 = a.T @ dz                                              # [Hd, V]
da = dz @ W2.T                                              # [B, Hd]
phi = torch.exp(-u ** 2 / 2) / math.sqrt(2 * math.pi)       # 标准正态 PDF
du = da * (Phi + u * phi)                                   # GELU'(u) = Φ(u) + u·φ(u)
dW1 = x.T @ du                                              # [D, Hd]
dx = du @ W1.T                                              # [B, D]
xa, W1a, W2a = (t.clone().requires_grad_() for t in (x, W1, W2))
F.cross_entropy(F.gelu(xa @ W1a) @ W2a, y).backward()
for n, m, g in (("dW1", dW1, W1a.grad), ("dW2", dW2, W2a.grad), ("dx", dx, xa.grad)):
    print(f"{n}: shape={tuple(m.shape)}  max|手写-autograd| = {(m - g).abs().max().item():.2e}")
