"""11 篇练习 2：RoPE 不解耦（直接旋转 k_nope/q_nope）时，权重吸收不再等价。运行：python 11_ex2.py"""
import sys, math, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import importlib; kvc = importlib.import_module("11_kv_compression")

torch.manual_seed(0)
m = kvc.TinyMLA()
h = torch.randn(32, 256, dtype=torch.float64)                       # [S, D]
S = h.shape[0]
pos = torch.arange(S, dtype=h.dtype)
inv_n = 10000 ** (-torch.arange(0, m.dn, 2, dtype=h.dtype) / m.dn)

def rope_n(x):                                                       # x: [H, S, dn]，按位置旋转
    a = pos[:, None] * inv_n
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * a.cos() - x2 * a.sin(), x1 * a.sin() + x2 * a.cos()], -1).flatten(-2)

c, kr = m.cache(h)
qn, qr = m.queries(h)
# 非吸收：展开 k_nope 后再旋转 —— 正确的“RoPE 加在 k^C 上”的结果
kn = (c @ m.W_UK).view(S, m.H, m.dn).transpose(0, 1)                # [H, S, dn]
v = (c @ m.W_UV).view(S, m.H, m.dv).transpose(0, 1)
ref = m._finish(rope_n(qn) @ rope_n(kn).transpose(-1, -2) + qr @ kr.T, v=v)
# 吸收：缓存里只有未旋转的 c_KV，旋转矩阵 R(n) 随 key 位置 n 变化，没法并进固定的 W_UK^T，只能只旋转 query
W_UK = m.W_UK.view(-1, m.H, m.dn).permute(1, 0, 2)                  # [H, dc, dn]
q_lat = rope_n(qn) @ W_UK.transpose(-1, -2)                         # [H, S, dc]
absorbed = m._finish(q_lat @ c.T + qr @ kr.T, c=c)
print(f"不解耦 RoPE：吸收 vs 非吸收 max|diff| = {(ref - absorbed).abs().max():.3e}")
print(f"参考：解耦 RoPE（原实现）max|diff| = {(m.naive(h) - m.absorbed(h)).abs().max():.2e}")
