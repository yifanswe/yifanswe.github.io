"""检查点间隔（Young/Daly）+ 蒙特卡洛验证 + ring/tree all-reduce 的 α-β 模型。

纯 CPU、纯 numpy，几秒跑完。结果写到 ./out/08_ckpt_nccl.txt。
输入数字的出处：
  - Llama 3 报告 arXiv 2407.21783 §3.3.4：54 天 419 次非计划中断、最多 16K 张 H100；
    §3.3.1 存储：持续 2 TB/s、峰值 7 TB/s；每卡检查点 1 MB–4 GB。
  - Young (1974) / Daly (2006, FGCS 22:303) 最优间隔 t_ckpt ≈ sqrt(2·δ·M) − δ。
  - nccl-tests doc/PERFORMANCE.md：busbw = algbw × 2(n−1)/n。
α（每跳启动延迟）、链路带宽 B 等是本脚本的假设，已在输出里标注。
"""
import math
import os

import numpy as np


def young_daly(delta, M):
    return math.sqrt(2 * delta * M) - delta if delta < M / 2 else M


def waste_model(tau, delta, M, R):
    # 一阶近似：每个周期多花 δ；每次故障平均丢半个周期 + 重启 R
    return delta / (tau + delta) + (tau + delta) / 2 / M + R / M


def simulate(tau, delta, M, R, work_h=2000.0, trials=200, seed=0):
    """故障服从指数分布（泊松到达）。返回有效训练时间占比。"""
    rng = np.random.default_rng(seed)
    eff = []
    for _ in range(trials):
        done, wall = 0.0, 0.0
        nxt = rng.exponential(M)                  # 距离下一次故障的时间
        while done < work_h:
            seg = min(tau, work_h - done) + delta  # 算 tau 再写 δ
            if nxt >= seg:
                wall += seg; nxt -= seg; done += seg - delta
            else:                                   # 段内故障：丢掉本段，重启 R
                wall += nxt + R; nxt = rng.exponential(M)
        eff.append(work_h / wall)
    return float(np.mean(eff))


def allreduce_time(S, N, B, alpha, algo):
    """α-β 模型。S 字节，N 个 rank，B 每 rank 单向带宽，alpha 每步启动延迟。"""
    if algo == "ring":
        return 2 * (N - 1) * alpha + 2 * (N - 1) / N * S / B
    # 双二叉树：reduce + broadcast，深度 log2 N；每个节点把一半数据收发两次（NCCL 2.4 博客）
    return 2 * math.log2(N) * alpha + 2 * S / B


def main(p):
    # ---------- 1. 检查点体量与写入时间 ----------
    p("[检查点体量]  存 fp32 主参数 + Adam m + v（12 B）+ bf16 参数（2 B）= 14 字节/参数；梯度不存")
    for name, psi in [("Llama-3 405B", 405e9), ("DeepSeek-V3 671B", 671e9)]:
        full = 14 * psi
        for bw in [2e12, 7e12]:
            p(f"  {name}: {full / 1e12:.2f} TB，存储 {bw / 1e12:.0f} TB/s 时同步写 {full / bw:.1f} s")

    # ---------- 2. 故障率 → MTTI ----------
    M_llama = 54 * 24 / 419
    p(f"\n[MTTI] Llama 3：54 天 419 次非计划中断 -> 平均 {M_llama:.2f} h 一次（最多 16K GPU）")
    per_gpu_h = M_llama * 16384
    for n in [1024, 4096, 16384, 65536]:
        p(f"  假设中断率与 GPU 数成正比：{n:>6} GPU -> MTTI {per_gpu_h / n:6.2f} h")

    # ---------- 3. Young/Daly 间隔 + 蒙特卡洛 ----------
    M, R = M_llama, 10 / 60       # 重启 10 分钟（假设）
    p(f"\n[最优间隔] M = {M:.2f} h, 重启 R = 10 min（假设）")
    p(f"{'δ(阻塞写)':>10} {'t_ckpt*':>9} {'模型有效率':>10} {'模拟有效率':>10}")
    for delta_s in [5, 30, 120, 600]:
        d = delta_s / 3600
        tau = young_daly(d, M)
        p(f"{delta_s:>8} s {tau * 60:>7.1f} m {1 - waste_model(tau, d, M, R):>10.1%} {simulate(tau, d, M, R):>10.1%}")
    d = 120 / 3600
    p("  δ=120 s 时扫一遍 t_ckpt（模拟）：")
    for tau_min in [5, 10, 20, 40, 80, 160]:
        p(f"    t_ckpt = {tau_min:>3} min -> 有效率 {simulate(tau_min / 60, d, M, R):.1%}")

    # ---------- 4. ring vs tree ----------
    p("\n[all-reduce α-β 模型] B = 50 GB/s/rank（400 Gb/s NIC），α = 5 µs/步（假设）")
    B, a = 50e9, 5e-6
    p(f"{'N':>6} {'S':>8} {'ring ms':>9} {'tree ms':>9} {'ring busbw GB/s':>16}")
    for N in [8, 64, 1024, 16384]:
        for S in [1e6, 1e9]:
            tr, tt = allreduce_time(S, N, B, a, "ring"), allreduce_time(S, N, B, a, "tree")
            busbw = S / tr * 2 * (N - 1) / N / 1e9
            p(f"{N:>6} {S / 1e6:>6.0f}MB {tr * 1e3:>9.3f} {tt * 1e3:>9.3f} {busbw:>16.1f}")


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)
    with open("out/08_ckpt_nccl.txt", "w") as f:
        main(lambda *x: (print(*x), print(*x, file=f)))
