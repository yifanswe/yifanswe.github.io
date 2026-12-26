"""10_rope.py — RoPE 实现、相对位置性质验证、频率谱与 YaRN / Llama-3.1 缩放曲线。

运行：python 10_rope.py     （Apple Silicon 上约数秒；优先 mps，回退 cpu）
输出：终端数字 + ./out/10-rope-frequencies.png、./out/10-rope-scaling.png（写到当前目录下的 out/）
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

torch.manual_seed(0)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
ASSETS = Path.cwd() / "out"
ASSETS.mkdir(exist_ok=True)


# ---------- 1. 没有位置信息时，注意力对输入顺序是“置换等变”的 ----------
def attention(q, k, v):
    # q,k,v: [seq, d]
    s = q @ k.T / math.sqrt(q.shape[-1])            # [seq, seq]
    return torch.softmax(s, -1) @ v                  # [seq, d]


def permutation_demo():
    seq, d = 6, 16
    x = torch.randn(seq, d, dtype=torch.float64)
    Wq, Wk, Wv = (torch.randn(d, d, dtype=torch.float64) for _ in range(3))
    perm = torch.randperm(seq)
    out = attention(x @ Wq, x @ Wk, x @ Wv)                       # [seq, d]
    xp = x[perm]
    out_p = attention(xp @ Wq, xp @ Wk, xp @ Wv)
    err = (out[perm] - out_p).abs().max().item()
    print(f"[置换] 打乱输入顺序后，输出只是同样被打乱：max|out[perm]-out_perm| = {err:.2e}")


# ---------- 2. RoPE ----------
def rope_freqs(head_dim, base=10000.0):
    # theta_i = base^(-2i/d), i=0..d/2-1 ；shape [head_dim/2]
    return base ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)


def apply_rope(x, pos, inv_freq):
    # x: [seq, head_dim]；pos: [seq]；inv_freq: [head_dim/2]
    # 相邻两维 (2i, 2i+1) 组成一对，按角度 pos*theta_i 旋转（GPT-NeoX/Llama HF 实现用“前半/后半”配对，数学等价）
    ang = pos[:, None].to(inv_freq.dtype) * inv_freq[None, :]     # [seq, head_dim/2]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]                           # 各 [seq, head_dim/2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


def relative_property_demo():
    d = 128
    inv = rope_freqs(d)
    q, k = torch.randn(d, dtype=torch.float64), torch.randn(d, dtype=torch.float64)
    print("[RoPE] 同一对 q,k，平移位置 (m,n) -> (m+t,n+t)，点积不变：")
    for m, n in [(10, 3), (1010, 1003), (50007, 50000)]:
        qm = apply_rope(q[None], torch.tensor([m]), inv)[0]
        kn = apply_rope(k[None], torch.tensor([n]), inv)[0]
        print(f"   m={m:>6}, n={n:>6}, m-n={m-n}: q·k = {(qm @ kn).item():+.10f}")
    # 范数不变（旋转是正交变换）
    qm = apply_rope(q[None], torch.tensor([12345]), inv)[0]
    print(f"[RoPE] |q|={q.norm():.6f}  |RoPE(q,12345)|={qm.norm():.6f}")
    # 和 torch 复数实现对照
    zq = torch.view_as_complex(q.view(-1, 2).contiguous())
    rot = torch.polar(torch.ones_like(inv), 12345 * inv)
    ref = torch.view_as_real(zq * rot).flatten()
    print(f"[RoPE] 与复数乘法实现的差 max = {(ref - qm).abs().max():.2e}")


def complex_view_demo():
    """复数视角：e^{i·mθ} 乘一个二维向量 (x1 + i·x2) = 把它旋转 mθ。三种写法逐行对照。"""
    T, d = 16, 128
    x = torch.randn(T, d, dtype=torch.float64)                    # x: [T, d_h]
    pos = torch.arange(T)
    inv = rope_freqs(d)                                            # [d_h/2]
    # (a) 实数写法：上面的 apply_rope，相邻两维配对
    a = apply_rope(x, pos, inv)
    # (b) 复数写法（Meta Llama 参考实现 precompute_freqs_cis / apply_rotary_emb 的形式）
    freqs_cis = torch.polar(torch.ones(T, d // 2, dtype=torch.float64),
                            pos[:, None].double() * inv[None])     # [T, d_h/2] complex，模长 1，辐角 m·θ_i
    xc = torch.view_as_complex(x.reshape(T, d // 2, 2))            # [T, d_h/2] complex：x[2i] + i·x[2i+1]
    b = torch.view_as_real(xc * freqs_cis).reshape(T, d)           # 逐元素复数乘 = 每对旋转
    # (c) Hugging Face rotate_half 写法：前半/后半配对。把相邻配对的维度重排成 [偶数维..., 奇数维...] 后应得到同样结果
    perm = torch.cat([torch.arange(0, d, 2), torch.arange(1, d, 2)])
    xh = x[:, perm]
    ang = pos[:, None].double() * inv[None]
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)   # [T, d_h]
    rotate_half = torch.cat([-xh[:, d // 2:], xh[:, :d // 2]], -1)
    c = xh * cos + rotate_half * sin
    print(f"[复数] 实数写法 vs freqs_cis 复数写法 max|diff| = {(a - b).abs().max():.2e}")
    print(f"[复数] 实数写法(重排后) vs HF rotate_half 写法 max|diff| = {(a[:, perm] - c).abs().max():.2e}")
    z = torch.tensor(complex(1.0, 0.0)) * torch.polar(torch.tensor(1.0), torch.tensor(math.pi / 2))
    print(f"[复数] (1,0) 乘 e^(i·π/2) = ({z.real:.3f}, {z.imag:.3f})  —— 逆时针转 90°")


def mps_batch_check():
    # 在 mps 上用 float32 跑一个 [batch, heads, seq, head_dim] 的版本，确认实现可批量
    B, H, S, D = 2, 8, 512, 128
    inv = rope_freqs(D).float().to(DEV)
    q = torch.randn(B, H, S, D, device=DEV)
    k = torch.randn(B, H, S, D, device=DEV)
    pos = torch.arange(S, device=DEV)
    qr, kr = apply_rope(q, pos, inv), apply_rope(k, pos, inv)
    # 平移 100 个位置后，所有 q_i·k_j 不变
    qr2, kr2 = apply_rope(q, pos + 100, inv), apply_rope(k, pos + 100, inv)
    s1 = qr @ kr.transpose(-1, -2)                                # [B,H,S,S]
    s2 = qr2 @ kr2.transpose(-1, -2)
    print(f"[RoPE/{DEV}] [2,8,512,128] 平移 100 后注意力分数最大相对误差 = "
          f"{((s1 - s2).abs().max() / s1.abs().max()).item():.2e}（float32）")


# ---------- 3. 频率谱 ----------
def spectrum():
    d = 128
    print("[频率] head_dim=128，每对维度旋转一整圈需要的 token 数（波长 2π/θ_i）：")
    for base in (10000.0, 500000.0):
        wl = 2 * math.pi / rope_freqs(d, base)
        print(f"   base={base:>8.0f}: 最短 {wl[0]:.2f}，第 32 对 {wl[32]:.0f}，最长 {wl[-1]:,.0f}；"
              f"波长 > 8192 的对数 = {(wl > 8192).sum().item()} / 64")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for base, c in ((10000.0, "C0"), (500000.0, "C3")):
        ax.semilogy(2 * math.pi / rope_freqs(d, base), c, label=f"base={int(base)}")
    for L, ls in ((8192, "--"), (131072, ":")):
        ax.axhline(L, color="gray", ls=ls, lw=1)
        ax.text(1, L * 1.2, f"{L} tokens", fontsize=8, color="gray")
    ax.set_xlabel("pair index i (0..63)")
    ax.set_ylabel("wavelength 2π/θ_i (tokens)")
    ax.set_title("RoPE wavelengths, head_dim=128")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / "10-rope-frequencies.png", dpi=130)


# ---------- 4. 上下文扩展：PI / NTK-aware / YaRN / Llama-3.1 ----------
def pi_freqs(d, base, s):
    return rope_freqs(d, base) / s                                # 所有频率统一除以 s


def ntk_freqs(d, base, s):
    return rope_freqs(d, base * s ** (d / (d - 2)))              # 改 base


def yarn_freqs(d, base, s, L_orig, alpha=1.0, beta=32.0):
    inv = rope_freqs(d, base)
    r = L_orig / (2 * math.pi / inv)                              # 训练长度内转了多少圈
    gamma = ((r - alpha) / (beta - alpha)).clamp(0, 1)            # 0: 完全插值, 1: 不动
    return inv / s * (1 - gamma) + inv * gamma


def yarn_mscale(s):
    return 0.1 * math.log(s) + 1.0                                # sqrt(1/t)，乘到 q 和 k 上


def llama31_freqs(d, base=500000.0, factor=8.0, low=1.0, high=4.0, L_orig=8192):
    # 与 HF transformers `_compute_llama3_parameters` 同一逻辑
    inv = rope_freqs(d, base)
    wl = 2 * math.pi / inv
    low_wl, high_wl = L_orig / low, L_orig / high                 # 8192, 2048
    out = torch.where(wl > low_wl, inv / factor, inv)
    smooth = (L_orig / wl - low) / (high - low)
    mid = (wl >= high_wl) & (wl <= low_wl)
    return torch.where(mid, (1 - smooth) * inv / factor + smooth * inv, out)


def scaling_curves():
    d = 128
    s = 8.0
    base = 10000.0
    curves = {
        "PI": pi_freqs(d, base, s), "NTK-aware": ntk_freqs(d, base, s),
        "YaRN (L=4096)": yarn_freqs(d, base, s, 4096),
    }
    ref = rope_freqs(d, base)
    print(f"[扩展] base=10000, s={s}: 新频率/原频率（第 0, 16, 32, 48, 63 对）")
    for k, v in curves.items():
        ratio = (v / ref)[[0, 16, 32, 48, 63]]
        print(f"   {k:<14}", " ".join(f"{x:.3f}" for x in ratio.tolist()))
    l31 = llama31_freqs(d) / rope_freqs(d, 500000.0)
    n_keep, n_div = (l31 > 0.999).sum().item(), (l31 < 0.1251).sum().item()
    print(f"   Llama-3.1 (base=5e5,factor=8): 不变 {n_keep} 对，除以 8 的 {n_div} 对，平滑过渡 {64-n_keep-n_div} 对")
    for s_ in (4, 8, 16, 32, 40):
        print(f"   YaRN 注意力温度 sqrt(1/t)=0.1 ln s+1: s={s_:>2} -> {yarn_mscale(s_):.4f}")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for (k, v), c in zip(curves.items(), ("C1", "C2", "C0")):
        ax.plot((v / ref).numpy(), c, label=k + " (base 1e4)")
    ax.plot(l31.numpy(), "C3--", label="Llama-3.1 llama3 (base 5e5)")
    ax.set_xlabel("pair index i (high freq → low freq)")
    ax.set_ylabel("new θ_i / old θ_i")
    ax.set_title("Context extension, scale factor 8")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "10-rope-scaling.png", dpi=130)


def extrapolation_demo():
    # 低频对在训练长度内没转满一圈：位置 > L 时出现训练中从未见过的角度
    d, L = 128, 4096
    inv = rope_freqs(d, 10000.0)
    ang_max_train = (L - 1) * inv[-1]
    print(f"[外推] base=1e4 最低频一对在 L={L} 内最大角度 {ang_max_train:.3f} rad "
          f"（{ang_max_train/(2*math.pi)*360:.1f}°）；位置 32768 时 {32767*inv[-1]:.3f} rad —— 训练时没见过")


if __name__ == "__main__":
    print("device:", DEV)
    permutation_demo()
    relative_property_demo()
    complex_view_demo()
    mps_batch_check()
    spectrum()
    extrapolation_demo()
    scaling_curves()
    print("PNG 写入", ASSETS)
