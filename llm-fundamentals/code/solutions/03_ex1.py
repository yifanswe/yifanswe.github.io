"""03 练习 1：初始 loss 与 logits 尺度。用法：python solutions/03_ex1.py"""
import math, torch, torch.nn.functional as F
torch.manual_seed(0)
B, D, V = 64, 8, 1000
x = torch.randn(B, D, dtype=torch.float64)                 # [B, D]
y = torch.randint(0, V, (B,))
for scale in (0.01, 0.1, 1.0, 10.0):
    W = torch.randn(D, V, dtype=torch.float64) * scale     # [D, V]
    z = x @ W                                               # logits [B, V]
    p_max = z.softmax(-1).max(-1).values.mean().item()
    print(f"W 乘数 {scale:5}: 初始 loss = {F.cross_entropy(z, y).item():8.3f}   ln(V) = {math.log(V):.3f}   "
          f"logits 标准差 {z.std().item():7.3f}   平均最大概率 {p_max:.3f}")
