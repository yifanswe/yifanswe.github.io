"""05_roofline.py — 在 Mac 上测 matmul 吞吐与内存带宽，画出本机 roofline。
运行：python 05_roofline.py   （输出数字 + ../assets/05-roofline-mac.png）
"""
import time, pathlib
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
OUT = pathlib.Path(__file__).resolve().parent.parent / "assets" / "05-roofline-mac.png"


def sync():
    if DEV == "mps":
        torch.mps.synchronize()


def bench(fn, iters, trials=3):
    fn(); sync()                                   # 预热（含 kernel 编译）
    best = float("inf")
    for _ in range(trials):                        # 取多次中最快的一次，减小抖动
        t = time.perf_counter()
        for _ in range(iters):
            fn()
        sync()
        best = min(best, (time.perf_counter() - t) / iters)
    return best


def measure_bandwidth():
    # 大张量拷贝：读 N 字节 + 写 N 字节，没有计算 -> 纯带宽
    n = 256 * 1024 * 1024 // 4                     # 256 MiB 的 fp32
    a = torch.empty(n, device=DEV); b = torch.empty_like(a)
    t = bench(lambda: b.copy_(a), 20)
    copy_bw = 2 * a.numel() * 4 / t                # bytes/s（读 + 写）
    t = bench(lambda: a.sum(), 20)
    read_bw = a.numel() * 4 / t                    # 只读：求和
    return copy_bw, read_bw


def matmul_point(M, K, N, dtype, iters):
    # C[M,N] = A[M,K] @ B[K,N]：FLOPs = 2MKN，最少搬运 = (MK + KN + MN) * 字节数
    A = torch.randn(M, K, device=DEV, dtype=dtype)
    B = torch.randn(K, N, device=DEV, dtype=dtype)
    t = bench(lambda: A @ B, iters)
    flops = 2 * M * K * N
    nbytes = (M * K + K * N + M * N) * A.element_size()
    return flops / t, flops / nbytes, t


def main():
    print(f"device={DEV}")
    copy_bw, read_bw = measure_bandwidth()
    print(f"[带宽] 256 MiB copy(读+写): {copy_bw/1e9:.1f} GB/s   256 MiB sum(只读): {read_bw/1e9:.1f} GB/s")
    bw = max(copy_bw, read_bw)

    print("[方阵 matmul] N x N @ N x N")
    peak = {}
    sq = {}
    for dtype in (torch.float32, torch.float16):
        name = str(dtype).split(".")[-1]
        sq[name] = []
        for n in (128, 256, 512, 1024, 2048, 4096):
            iters = 200 if n <= 512 else (30 if n <= 2048 else 8)
            f, ai, t = matmul_point(n, n, n, dtype, iters)
            sq[name].append((ai, f))
            print(f"  {name:8s} N={n:5d}  intensity={ai:7.1f} FLOP/B  {f/1e12:6.2f} TFLOPS  ({t*1e3:7.3f} ms)")
        peak[name] = max(f for _, f in sq[name])

    print("[decode 形状] x[B,4096] @ W[4096,4096] (fp16)，B = 一步 decode 的批大小")
    dec = []
    for B in (1, 4, 16, 64, 256, 1024):
        f, ai, t = matmul_point(B, 4096, 4096, torch.float16, 100)
        bw_eff = (B * 4096 + 4096 * 4096 + B * 4096) * 2 / t
        dec.append((ai, f, B))
        print(f"  B={B:5d}  intensity={ai:7.1f} FLOP/B  {f/1e12:6.3f} TFLOPS  有效带宽 {bw_eff/1e9:6.1f} GB/s  ({t*1e6:8.1f} us)")

    # 启动开销：极小 kernel 的耗时下限
    x = torch.randn(16, device=DEV)
    t = bench(lambda: x.add_(1.0), 2000)
    print(f"[launch] 16 元素 add_ 每次 {t*1e6:.1f} us（≈ 每个 kernel 的固定开销）")

    # ---------- 画 roofline ----------
    import numpy as np
    P = peak["float16"]
    ridge = P / bw
    print(f"[roofline] 实测峰值 fp16 {P/1e12:.2f} TFLOPS / 带宽 {bw/1e9:.1f} GB/s -> 拐点 {ridge:.1f} FLOP/B")
    xs = np.logspace(-1, 4, 200)
    plt.figure(figsize=(7.5, 4.8))
    plt.loglog(xs, np.minimum(P, xs * bw) / 1e12, "k-", lw=2, label=f"实测屋顶：min({P/1e12:.1f} TFLOPS, {bw/1e9:.0f} GB/s x 强度)")
    for name, mk in (("float32", "s"), ("float16", "o")):
        a = np.array(sq[name])
        plt.loglog(a[:, 0], a[:, 1] / 1e12, mk + "--", label=f"方阵 matmul {name} (N=128..4096)")
    a = np.array([(p[0], p[1]) for p in dec])
    plt.loglog(a[:, 0], a[:, 1] / 1e12, "^-", color="tab:red", label="decode 形状 [B,4096]x[4096,4096] fp16")
    for ai, f, B in dec:
        plt.annotate(f"B={B}", (ai, f / 1e12), textcoords="offset points", xytext=(4, -10), fontsize=8, color="tab:red")
    plt.axvline(ridge, color="gray", ls=":")
    plt.xlabel("算术强度 (FLOP / byte)")
    plt.ylabel("TFLOPS")
    plt.title(f"Roofline on {DEV} (Apple M1 实测)")
    plt.legend(fontsize=8, loc="lower right")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT, dpi=130)
    print(f"saved {OUT}")


if __name__ == "__main__":
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    main()
