"""08_parallel_sim.py —— 在 CPU 上用 torch.distributed（gloo 后端）模拟数据并行与张量并行。

运行：python 08_parallel_sim.py
  1) 起 4 个进程，验证 all-reduce / all-gather / reduce-scatter 语义，以及 ring all-reduce 的手写实现与内置结果一致；
  2) 数据并行（DDP 风格）：每个进程算一份数据的梯度，all-reduce 平均后与单进程全量 batch 梯度比较；
  3) 张量并行（Megatron MLP）：W1 按列切、W2 按行切，只在最后 all-reduce 一次，结果与完整矩阵乘一致；
  4) ZeRO 各阶段每卡显存计算器（纯算术）。
只用 CPU；真实多卡请用 NCCL 后端（见文章 TODO）。
"""
import os, socket, time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 4


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def ring_all_reduce(x: torch.Tensor) -> torch.Tensor:
    """手写 ring all-reduce = reduce-scatter (N-1 步) + all-gather (N-1 步)。
    x: [n]，n 可被 world 整除。每步每个进程只发 n/N 个元素给右邻居。"""
    r, N = dist.get_rank(), dist.get_world_size()
    chunks = list(x.clone().chunk(N))            # N 块，每块 [n/N]
    right, left = (r + 1) % N, (r - 1) % N
    sent = 0
    # reduce-scatter：第 s 步发送块 (r - s) % N，接收块 (r - s - 1) % N 并累加
    for s in range(N - 1):
        send_idx, recv_idx = (r - s) % N, (r - s - 1) % N
        buf = torch.empty_like(chunks[recv_idx])
        req = dist.isend(chunks[send_idx].contiguous(), right)
        dist.recv(buf, left); req.wait()
        chunks[recv_idx] = chunks[recv_idx] + buf
        sent += chunks[send_idx].numel()
    # 此时进程 r 持有块 (r + 1) % N 的完整和；all-gather 把它传一圈
    for s in range(N - 1):
        send_idx, recv_idx = (r + 1 - s) % N, (r - s) % N
        buf = torch.empty_like(chunks[recv_idx])
        req = dist.isend(chunks[send_idx].contiguous(), right)
        dist.recv(buf, left); req.wait()
        chunks[recv_idx] = buf
        sent += chunks[send_idx].numel()
    return torch.cat(chunks), sent


def worker(rank, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"; os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    torch.manual_seed(0)
    log = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)

    # ---------- 1. 集合通信语义 ----------
    x = torch.arange(WORLD, dtype=torch.float32) + 10 * rank    # x: [N]，WORLD=4 时 rank r 持有 [10r, 10r+1, 10r+2, 10r+3]
    y = x.clone(); dist.all_reduce(y)                            # 所有 rank 得到逐元素和
    gathered = [torch.empty(WORLD) for _ in range(WORLD)]; dist.all_gather(gathered, x)
    rs = torch.empty(1); dist.reduce_scatter(rs, list(x.clone().chunk(WORLD)))  # gloo 可能不支持，下面兜底
    log("[集合通信] rank0 的 x =", x.tolist())
    log("  all_reduce(sum)      ->", y.tolist())
    log("  all_gather           ->", torch.stack(gathered).tolist())
    log("  reduce_scatter rank0 ->", rs.tolist(), "（= all_reduce 结果的第 0 块）")

    big = torch.randn((1 << 20) // WORLD * WORLD) * (rank + 1)  # big: [≈1M] float32 ≈ 4 MB，长度取 N 的整数倍
    ref = big.clone(); dist.all_reduce(ref)
    mine, sent = ring_all_reduce(big)
    log(f"  手写 ring all-reduce 与内置结果最大误差 = {(mine - ref).abs().max().item():.2e}")
    log(f"  每个 rank 发送元素数 = {sent}，理论 2(N-1)/N*n = {2 * (WORLD - 1) / WORLD * big.numel():.0f}")

    # ---------- 2. 数据并行 ----------
    D, H, B = 64, 256, 32                                        # 每个 rank 本地 batch = B
    torch.manual_seed(1)
    W = torch.randn(D, H) * 0.02                                 # 所有 rank 参数相同（同种子）
    X_all = torch.randn(WORLD * B, D); Y_all = torch.randn(WORLD * B, H)  # 全局 batch: [4B, D]
    Xl, Yl = X_all[rank * B:(rank + 1) * B], Y_all[rank * B:(rank + 1) * B]  # 本地分片: [B, D]
    Wl = W.clone().requires_grad_()
    ((Xl @ Wl - Yl) ** 2).mean().backward()                      # 本地梯度
    g = Wl.grad.clone(); dist.all_reduce(g); g /= WORLD           # DDP：梯度 all-reduce 后取平均
    Wf = W.clone().requires_grad_()
    ((X_all @ Wf - Y_all) ** 2).mean().backward()                # 单进程全量 batch 的参考梯度
    log(f"[数据并行] all-reduce 平均梯度 vs 全量 batch 梯度 最大误差 = {(g - Wf.grad).abs().max().item():.2e}")

    # ---------- 3. 张量并行（Megatron MLP） ----------
    T, d, ff = 8, 64, 256                                        # T 个 token, 隐藏 d, FFN 中间 ff
    torch.manual_seed(2)
    X = torch.randn(T, d); W1 = torch.randn(d, ff) * 0.1; W2 = torch.randn(ff, d) * 0.1
    full = torch.nn.functional.gelu(X @ W1) @ W2                 # 参考: [T, d]
    W1_r = W1.chunk(WORLD, dim=1)[rank]                          # 列切: [d, ff/N]
    W2_r = W2.chunk(WORLD, dim=0)[rank]                          # 行切: [ff/N, d]
    h_r = torch.nn.functional.gelu(X @ W1_r)                     # [T, ff/N]，GELU 逐元素，无需通信
    out = h_r @ W2_r                                             # [T, d] 部分和
    dist.all_reduce(out)                                         # 唯一一次通信
    log(f"[张量并行] W1 列切 {tuple(W1_r.shape)}, W2 行切 {tuple(W2_r.shape)}; "
        f"all-reduce 后与完整 MLP 最大误差 = {(out - full).abs().max().item():.2e}")
    # 反例：若 W1 按行切，GELU 前就必须先求和，否则错
    W1_bad = W1.chunk(WORLD, dim=0)[rank]; Xb = X.chunk(WORLD, dim=1)[rank]
    wrong = torch.nn.functional.gelu(Xb @ W1_bad) @ W2           # 未求和就过非线性
    wrong_sum = wrong.clone(); dist.all_reduce(wrong_sum)
    log(f"  反例：W1 行切后直接过 GELU 再求和，误差 = {(wrong_sum - full).abs().max().item():.2e}（错误）")

    # 计时：gloo 本机 all-reduce 带宽（仅作参考，和 NVLink 无可比性）
    t = torch.randn(1 << 22)                                     # 16 MB
    dist.barrier(); t0 = time.time()
    for _ in range(5): dist.all_reduce(t)
    dt = (time.time() - t0) / 5
    algbw = t.numel() * 4 / dt / 1e9
    log(f"[带宽] gloo 本机 16MB all-reduce: {dt*1e3:.1f} ms，algbw {algbw:.2f} GB/s，busbw {algbw*2*(WORLD-1)/WORLD:.2f} GB/s")
    dist.destroy_process_group()


def zero_memory(P, N, stage, k=12):
    """每卡显存（GB），只算参数/梯度/优化器状态，不含激活。
    P: 参数量；N: DP 规模；混合精度 Adam：bf16 参数 2P + bf16 梯度 2P + fp32 主参数/m/v 共 k*P（k=12）。"""
    p, g, o = 2 * P, 2 * P, k * P
    if stage >= 1: o /= N
    if stage >= 2: g /= N
    if stage >= 3: p /= N
    return (p + g + o) / 1e9


if __name__ == "__main__":
    port = free_port()
    mp.spawn(worker, args=(port,), nprocs=WORLD, join=True)
    print("\n[ZeRO 每卡显存，仅模型状态，GB]  (2+2+12 字节/参数)")
    print(f"{'模型':>8} {'DP':>4} {'DDP':>8} {'ZeRO-1':>8} {'ZeRO-2':>8} {'ZeRO-3':>8}")
    for name, P in [("7B", 7e9), ("70B", 70e9)]:
        for N in (8, 64):
            print(f"{name:>8} {N:>4} " + " ".join(f"{zero_memory(P, N, s):8.1f}" for s in range(4)))
