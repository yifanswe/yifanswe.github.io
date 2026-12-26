"""10 篇练习 1：把 V 也旋转，输出不再只依赖相对位置。运行：python 10_ex1.py"""
import sys, math, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import importlib; rope = importlib.import_module("10_rope")

torch.manual_seed(0)
d, T = 64, 8
inv = rope.rope_freqs(d)
q, k, v = (torch.randn(T, d, dtype=torch.float64) for _ in range(3))   # [T, d_h]

def out(shift, rotate_v):
    pos = torch.arange(T) + shift
    qr, kr = rope.apply_rope(q, pos, inv), rope.apply_rope(k, pos, inv)
    vv = rope.apply_rope(v, pos, inv) if rotate_v else v
    p = torch.softmax(qr @ kr.T / math.sqrt(d), -1)                     # [T, T]
    return p @ vv                                                       # [T, d_h]

for rv in (False, True):
    diff = (out(0, rv) - out(1000, rv)).abs().max().item()
    print(f"rotate_v={rv}: 平移 1000 后输出 max|diff| = {diff:.2e}")
