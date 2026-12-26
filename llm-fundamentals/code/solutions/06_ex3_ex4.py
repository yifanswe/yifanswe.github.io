"""06 练习 3、4 参考解答：递增分数下的条件重缩放次数；Flash-Decoding 段数扫描。只打印。"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from importlib import import_module

fa = import_module("06_flash_attention")       # 复用 flash_decoding / naive_attention

# ---- 练习 3：s 递增，每块涨 200/4095*64 ≈ 3.1 ----
n, d, bc, tau = 4096, 64, 64, 8.0
rng = np.random.default_rng(0)
v = rng.standard_normal((n, d))
s = np.linspace(0, 200, n)                      # log2 域分数: [n]
exact = (np.exp2(s - s.max()) @ v) / np.exp2(s - s.max()).sum()
for mode in ("always", "conditional"):
    m, l, acc, r = -np.inf, 0.0, np.zeros(d), 0
    for j in range(0, n, bc):
        blk = s[j:j + bc]
        if mode == "always" or blk.max() - m > tau:
            m_new = max(m, blk.max())
            if m != -np.inf and m_new != m:
                r += 1
            a = np.exp2(m - m_new) if m != -np.inf else 0.0
            l, acc, m = a * l, a * acc, m_new
        p = np.exp2(blk - m)
        l += p.sum(); acc += p @ v[j:j + bc]
    print(f"ex3 {mode:11s}: rescales={r:2d}/63, max abs error={np.abs(acc / l - exact).max():.2e}")

# ---- 练习 4：段数 1..256 ----
N, D = 32768, 128
q = rng.standard_normal(D); k = rng.standard_normal((N, D)); vv = rng.standard_normal((N, D))
ref = fa.naive_attention(q[None], k, vv)[0]
for sp in (1, 4, 16, 64, 256):
    print(f"ex4 splits={sp:3d}: tokens/split={N // sp:5d}  max abs error={np.abs(fa.flash_decoding(q, k, vv, sp) - ref).max():.2e}")
