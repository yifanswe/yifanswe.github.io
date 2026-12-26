"""13 线性注意力：并行形式 = 循环形式 = 分块形式；DeltaNet；关联回忆（associative recall）对比。

运行：python 13_linear_attention.py
输出：三种形式的数值差、各方法在不同"存储对数"下的检索准确率，以及 13_linear_attention.png
只依赖 torch / numpy / matplotlib；Apple Silicon 上几秒到几十秒。
"""
import math
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(0)
dtype = torch.float64  # 用 float64 做"是否相等"的验证，误差只剩舍入


# ---------- 1. 三种计算形式 ----------
def softmax_attention(Q, K, V):
    # Q, K, V: [L, d]；因果 softmax 注意力，返回 [L, d]
    L, d = Q.shape
    s = Q @ K.T / math.sqrt(d)                                   # [L, L]
    s = s.masked_fill(torch.triu(torch.ones(L, L, dtype=torch.bool), 1), float("-inf"))
    return torch.softmax(s, -1) @ V


def linear_attention_parallel(Q, K, V):
    # 去掉 softmax：O = (Q K^T ⊙ M) V，M 是下三角因果掩码。仍是 O(L^2 d)
    L = Q.shape[0]
    M = torch.tril(torch.ones(L, L, dtype=Q.dtype))              # [L, L]
    return ((Q @ K.T) * M) @ V                                    # [L, d]


def linear_attention_recurrent(Q, K, V):
    # S_t = S_{t-1} + v_t k_t^T ；o_t = S_t q_t 。状态 S: [d_v, d_k]，与 L 无关
    L, dk = K.shape
    dv = V.shape[1]
    S = torch.zeros(dv, dk, dtype=Q.dtype)
    out = []
    for t in range(L):
        S = S + torch.outer(V[t], K[t])                           # 写入：外积 [d_v, d_k]
        out.append(S @ Q[t])                                      # 读出：[d_v]
    return torch.stack(out)


def linear_attention_chunkwise(Q, K, V, C=16):
    # 分块：块内用并行形式（矩阵乘，GPU 友好），块间用状态传递（每块一次）
    L, dk = K.shape
    S = torch.zeros(V.shape[1], dk, dtype=Q.dtype)
    Mc = torch.tril(torch.ones(C, C, dtype=Q.dtype))
    out = []
    for s in range(0, L, C):
        q, k, v = Q[s:s + C], K[s:s + C], V[s:s + C]              # 各 [C, d]
        inter = q @ S.T                                           # 前面所有块的贡献 [C, d_v]
        intra = ((q @ k.T) * Mc[:len(q), :len(q)]) @ v            # 块内贡献 [C, d_v]
        out.append(inter + intra)
        S = S + v.T @ k                                           # 一次把整块写进状态
    return torch.cat(out)


def deltanet_recurrent(Q, K, V, beta, alpha=None):
    # DeltaNet: S_t = S_{t-1} - beta_t (S_{t-1} k_t - v_t) k_t^T
    # Gated DeltaNet: 先乘衰减 alpha_t ∈ (0,1)：S_t = alpha_t S_{t-1} - beta_t (alpha_t S_{t-1} k_t - v_t) k_t^T
    L, dk = K.shape
    S = torch.zeros(V.shape[1], dk, dtype=Q.dtype)
    out = []
    for t in range(L):
        if alpha is not None:
            S = alpha[t] * S
        pred = S @ K[t]                                           # 当前记忆对 k_t 的"预测值" [d_v]
        S = S - beta[t] * torch.outer(pred - V[t], K[t])          # 只修正 k_t 方向上的误差
        out.append(S @ Q[t])
    return torch.stack(out)


L, d = 256, 32
Q, K, V = (torch.randn(L, d, dtype=dtype) for _ in range(3))
o_par = linear_attention_parallel(Q, K, V)
o_rec = linear_attention_recurrent(Q, K, V)
o_chk = linear_attention_chunkwise(Q, K, V)
print(f"[形式等价] L={L}, d={d}: max|parallel-recurrent|={float((o_par - o_rec).abs().max()):.2e}, "
      f"max|parallel-chunkwise|={float((o_par - o_chk).abs().max()):.2e}")
print(f"[状态大小] 线性注意力每层每头状态 = d_v*d_k = {d * d} 个数，不随 L 变；"
      f"softmax 的 KV cache = 2*L*d = {2 * L * d} 个数（L={L}）")


# ---------- 2. 关联回忆：存 n 对 (k_i, v_i)，再用 k_i 查 v_i ----------
def recall_accuracy(n, d=64, trials=20, seed=0):
    g = torch.Generator().manual_seed(seed)
    acc = {"softmax 注意力": 0.0, "线性注意力": 0.0, "DeltaNet（β=1）": 0.0, "DeltaNet（β=1，过 3 遍）": 0.0}
    for _ in range(trials):
        Kx = torch.randn(n, d, generator=g, dtype=dtype)
        Kx = Kx / Kx.norm(dim=1, keepdim=True)                    # 单位长度的 key [n, d]
        Vx = torch.randn(n, d, generator=g, dtype=dtype)          # value [n, d]

        def score(R):                                             # R: [n, d] 检索结果
            # 检索质量 = 读出向量与正确 value 的余弦相似度（1 表示完全取回，0 表示无关）
            return float(torch.nn.functional.cosine_similarity(R, Vx, dim=1).mean())

        # softmax：KV cache 存下全部 n 对，用 q=k_i 查询（温度设为 1/sqrt(d)·8 让分布够尖）
        P = torch.softmax(Kx @ Kx.T * 8.0, -1)
        acc["softmax 注意力"] += score(P @ Vx) / trials
        # 线性注意力：S = sum v k^T
        S = Vx.T @ Kx                                             # [d, d]
        acc["线性注意力"] += score(Kx @ S.T) / trials
        # DeltaNet：顺序写入
        for name, passes in [("DeltaNet（β=1）", 1), ("DeltaNet（β=1，过 3 遍）", 3)]:
            S = torch.zeros(d, d, dtype=dtype)
            for _ in range(passes):
                for i in range(n):
                    S = S - torch.outer(S @ Kx[i] - Vx[i], Kx[i])
            acc[name] += score(Kx @ S.T) / trials
    return acc


ns = [4, 8, 16, 32, 48, 64, 96, 128, 256]
D = 64
table = {n: recall_accuracy(n, D) for n in ns}
names = list(table[ns[0]].keys())
print(f"\n[关联回忆] key/value 维度 d={D}（状态矩阵 {D}x{D}），20 次随机试验，读出与正确 value 的平均余弦相似度")
print(f"{'n 对':>5} | " + " | ".join(f"{m}" for m in names))
for n in ns:
    print(f"{n:>5} | " + " | ".join(f"{table[n][m]:.3f}" for m in names))


# ---------- 3. 遗忘：Gated DeltaNet 的 alpha 让旧记忆衰减 ----------
# 先存 32 对，再把同一批 key 重新绑定到新的 value；问：读出的是新值还是旧值？
g = torch.Generator().manual_seed(1)
n = 32
Kx = torch.randn(n, D, generator=g, dtype=dtype); Kx = Kx / Kx.norm(dim=1, keepdim=True)
V_old = torch.randn(n, D, generator=g, dtype=dtype); V_new = torch.randn(n, D, generator=g, dtype=dtype)
Ks, Vs = torch.cat([Kx, Kx]), torch.cat([V_old, V_new])
S_lin = Vs.T @ Ks
S_delta = torch.zeros(D, D, dtype=dtype)
for i in range(2 * n):
    S_delta = S_delta - torch.outer(S_delta @ Ks[i] - Vs[i], Ks[i])


def cos_to(S, Vt):
    R = Kx @ S.T
    return float(torch.nn.functional.cosine_similarity(R, Vt, dim=1).mean())


print(f"\n[覆盖写] 同一组 {n} 个 key 先绑旧值再绑新值：")
print(f"  线性注意力  读出与新值余弦={cos_to(S_lin, V_new):.3f}，与旧值余弦={cos_to(S_lin, V_old):.3f}")
print(f"  DeltaNet    读出与新值余弦={cos_to(S_delta, V_new):.3f}，与旧值余弦={cos_to(S_delta, V_old):.3f}")

# n > d 时 DeltaNet 记住的是"最近写入的"：按写入先后分组看
n = 128
Kx = torch.randn(n, D, generator=g, dtype=dtype); Kx = Kx / Kx.norm(dim=1, keepdim=True)
Vx = torch.randn(n, D, generator=g, dtype=dtype)
S_lin = Vx.T @ Kx
S_delta = torch.zeros(D, D, dtype=dtype)
for i in range(n):
    S_delta = S_delta - torch.outer(S_delta @ Kx[i] - Vx[i], Kx[i])
for name, S in [("线性注意力", S_lin), ("DeltaNet", S_delta)]:
    c = torch.nn.functional.cosine_similarity(Kx @ S.T, Vx, dim=1)
    print(f"  n={n}>d：{name:6s} 最早 32 对余弦={float(c[:32].mean()):.3f}，最近 32 对余弦={float(c[-32:].mean()):.3f}")

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(7, 4.2))
for m, c in zip(names, ["k", "tab:red", "tab:blue", "tab:cyan"]):
    ax.plot(ns, [table[n][m] for n in ns], "o-", color=c, label=m)
ax.axvline(D, color="gray", ls="--"); ax.text(D * 1.03, 0.12, f"n = d = {D}", color="gray")
ax.set_xscale("log", base=2); ax.set_xlabel("存入的 (key, value) 对数 n"); ax.set_ylabel("读出与正确 value 的余弦相似度")
ax.set_title(f"关联回忆：固定大小状态 {D}×{D} 能记住多少对"); ax.grid(alpha=.3); ax.legend()
fig.tight_layout()
out = __file__.replace(".py", ".png")
fig.savefig(out, dpi=120)
print("saved", out)
