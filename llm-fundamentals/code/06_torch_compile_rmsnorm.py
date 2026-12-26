"""06 附：融合 RMSNorm —— Triton kernel 的分块/掩码逻辑在 numpy 里模拟一遍，
再在本机上试 torch.compile 与图中断（graph break）。

运行：python 06_torch_compile_rmsnorm.py      （Mac 上用 mps，回退 cpu；输出只打印，不写文件）
"""
import time

import numpy as np
import torch
import torch._dynamo as dynamo


# ---------- 1. 用 numpy 模拟 Triton 的"一个程序实例处理一行、按 BLOCK 分块、尾块用掩码" ----------
def rmsnorm_tiled_numpy(x, w, eps=1e-6, BLOCK=128):
    # x: [rows, D]; w: [D]
    rows, D = x.shape
    y = np.empty_like(x)
    for row in range(rows):                       # Triton 里：pid = tl.program_id(0)
        acc = 0.0
        for off in range(0, D, BLOCK):            # 第一遍：累加平方和
            cols = off + np.arange(BLOCK)
            mask = cols < D                        # 尾块越界的列被屏蔽
            xb = np.where(mask, x[row, np.minimum(cols, D - 1)], 0.0)
            acc += float((xb * xb).sum())
        rstd = 1.0 / np.sqrt(acc / D + eps)
        for off in range(0, D, BLOCK):            # 第二遍：归一化并乘权重，写回
            cols = off + np.arange(BLOCK)
            mask = cols < D
            c = cols[mask]
            y[row, c] = x[row, c] * rstd * w[c]
    return y


def rmsnorm_ref(x, w, eps=1e-6):
    # x: [..., D]
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def main():
    torch.manual_seed(0)
    print("== 1. numpy 模拟 Triton 分块 + 掩码（D=1000 不是 BLOCK=128 的倍数）")
    x = np.random.randn(4, 1000).astype(np.float32)
    w = np.random.randn(1000).astype(np.float32)
    ref = rmsnorm_ref(torch.from_numpy(x), torch.from_numpy(w)).numpy()
    print(f"  max|tiled - ref| = {np.abs(rmsnorm_tiled_numpy(x, w) - ref).max():.3e}")

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"\n== 2. torch.compile on {dev}, torch {torch.__version__}")
    xs = torch.randn(4096, 4096, device=dev)
    ws = torch.randn(4096, device=dev)

    def sync():
        if dev == "mps":
            torch.mps.synchronize()

    def bench(fn, iters=20):
        fn(xs, ws); sync()
        best = 1e9
        for _ in range(3):
            t = time.perf_counter()
            for _ in range(iters):
                fn(xs, ws)
            sync()
            best = min(best, (time.perf_counter() - t) / iters)
        return best

    try:
        t0 = time.perf_counter()
        comp = torch.compile(rmsnorm_ref)
        out = comp(xs, ws); sync()
        print(f"  首次调用（含编译）: {time.perf_counter() - t0:.2f} s")
        print(f"  max|compiled - eager| = {(out - rmsnorm_ref(xs, ws)).abs().max().item():.3e}")
        te, tc = bench(rmsnorm_ref), bench(comp)
        gb = 2 * xs.numel() * 4 / 1e9            # 理想：读 x 一次、写 y 一次
        print(f"  eager    {te*1e3:7.3f} ms  (按理想 2 次搬运算 {gb/te:6.1f} GB/s)")
        print(f"  compiled {tc*1e3:7.3f} ms  (按理想 2 次搬运算 {gb/tc:6.1f} GB/s)")
    except Exception as e:  # 记录真实失败原因，不伪造结果
        print(f"  torch.compile 失败: {type(e).__name__}: {str(e)[:200]}")

    print("\n== 3. 图中断（graph break）：函数中间有 print / .item() 数据依赖分支")

    def f_break(x, w):
        y = rmsnorm_ref(x, w)
        print("debug")                            # 有副作用的 Python 调用：Dynamo 无法放进图里
        if y.sum().item() > 0:                    # .item() 把张量值拉回 Python：数据依赖控制流
            y = y * 2
        return y + 1

    def f_clean(x, w):
        y = rmsnorm_ref(x, w)
        y = torch.where(y.sum() > 0, y * 2, y)    # 用张量运算表达分支，留在图里
        return y + 1

    xc, wc = torch.randn(8, 64), torch.randn(64)
    for name, fn in [("f_break", f_break), ("f_clean", f_clean)]:
        dynamo.reset()
        ex = dynamo.explain(fn)(xc, wc)
        print(f"  {name}: graphs={ex.graph_count} graph_breaks={ex.graph_break_count}")
        for r in ex.break_reasons:
            print(f"     reason: {str(r.reason).splitlines()[0][:110]}")


if __name__ == "__main__":
    main()
