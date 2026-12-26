"""06 练习 2 参考解答：FA1 循环顺序（外层 K/V 块，内层 Q 块），状态每次读写 HBM 数组。"""
import numpy as np


def fa1(q, k, v, br=64, bc=64):
    n, d = q.shape
    scale = 1 / np.sqrt(d)
    o = np.zeros((n, d), q.dtype)          # "HBM" 里的 O（已归一化）: [n, d]
    l = np.zeros(n, q.dtype)               # "HBM" 里的 l: [n]
    m = np.full(n, -np.inf, q.dtype)       # "HBM" 里的 m: [n]
    o_rw = 0                               # 对 O 块的读+写次数
    for j in range(0, n, bc):              # 外层：K/V 块
        kj, vj = k[j:j + bc], v[j:j + bc]
        for i in range(0, n, br):          # 内层：Q 块
            s = q[i:i + br] @ kj.T * scale                 # [br, bc]
            mi, li, oi = m[i:i + br], l[i:i + br], o[i:i + br]   # 读出
            m_new = np.maximum(mi, s.max(1))
            p = np.exp(s - m_new[:, None])
            l_new = np.exp(mi - m_new) * li + p.sum(1)
            # O 存的是归一化结果：先乘回旧 l 还原累加器，再除新 l
            o[i:i + br] = ((np.exp(mi - m_new) * li)[:, None] * oi + p @ vj) / l_new[:, None]
            m[i:i + br], l[i:i + br] = m_new, l_new         # 写回
            o_rw += 2
    return o, o_rw


rng = np.random.default_rng(0)
n, d = 1000, 64
q, k, v = (rng.standard_normal((n, d)).astype(np.float32) for _ in range(3))
s = q @ k.T / np.sqrt(d)
p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
o, rw = fa1(q, k, v)
Tr = Tc = -(-n // 64)
print(f"max|O_fa1 - O_naive| = {np.abs(o - p @ v).max():.3e}")
print(f"O 块读+写次数 = {rw} = 2 x T_r x T_c = 2 x {Tr} x {Tc}; FA2 只写 T_r = {Tr} 次")
