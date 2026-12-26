"""14 读论文配套：用模型结构复核 HorizonKV README 的 KV 数字，并模拟 Quest 式按页上界选块的召回率。
运行：python 14_check_claims.py
"""
import numpy as np
import torch

MiB, GiB = 2**20, 2**30
print("== 1. 复核 Llama-3.1-8B 的全量 KV（32 层，8 个 KV 头，head_dim 128，bf16）")
kv_tok = 2 * 32 * 8 * 128 * 2
for T in (65536, 131072, 1048576):
    print(f"  T={T:>8}: {kv_tok*T/MiB:>10.1f} MiB")
print("  README 写 128K 全量 16,388.0 MiB；HKV 56.61 MiB -> 比值", round(16388.0 / 56.61, 1))
print("  README 写 1M 全量 128.00 GiB -> 比值", round(128 * 1024 / 56.61, 1))

print("== 2. 复核 Qwen4-35B-A3B 声称（10 个全注意力层，1M token 25.00 GiB）")
per_tok_layer = 25 * GiB / 1048576 / 10
print(f"  反推每 token 每层 KV = {per_tok_layer:.0f} 字节；25 GiB / 10 MiB = {25*1024/10:.0f}x")
# config.json：10 层 QSA，2 个 KV 头，head_dim 256 -> bf16 K+V 每 token 每层 2048 B
cfg = 2 * 2 * 256 * 2
print(f"  由 config 算 bf16 K+V = {cfg} 字节/token/层 -> 1M token {cfg*10*1048576/GiB:.2f} GiB")
print(f"  arXiv 2612.17856：bf16 含索引器 20.3 MiB/千token -> 1M {20.3*1024/1024:.2f} GiB；NVFP4 5.9 MiB/千token -> {5.9*1024/1024:.2f} GiB")
print(f"  若对照 vLLM 配方的 NVFP4 KV（约 5.9 GiB），压缩比 = {5.9*1024/10:.0f}x；对照 SGLang 的 BF16（约 20.3 GiB）= {20.3*1024/10:.0f}x；README 对照 MLX 25 GiB = 2560x")
print(f"  NVMe 10.40 GiB / 1M token = {10.40*GiB/1048576/10:.0f} 字节/token/层（int8 + 索引）")

print("== 3. 模拟：Quest 式 min/max 上界 vs MoBA 式块均值，key 为独立同分布随机向量（与第 12 篇的\"同页 key 相关\"设置互补）")
import sys
T, d, page, keep_tokens = 8192, 128, 16, 1024           # 保留 1024 token = 12.5% 的页
AMP = 0.6                                               # 针 = 随机 key + AMP * q
if len(sys.argv) > 1: d = int(sys.argv[1])               # 练习用：python 14_check_claims.py 16 64 0.6
if len(sys.argv) > 2: page = int(sys.argv[2])
if len(sys.argv) > 3: AMP = float(sys.argv[3])
keep_pages = keep_tokens // page


def one_trial(seed):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(T, d, generator=g)                  # k: [T, d] 独立同分布，同页 key 互不相关
    q = torch.randn(d, generator=g)                     # q: [d]
    needles = torch.randperm(T, generator=g)[:8]        # 8 根针，各在不同位置
    k[needles] += AMP * q                               # 针与 q 的点积约高出 AMP*|q|^2
    scores = k @ q                                      # [T] 精确打分
    true_top = set(torch.topk(scores, 32).indices.tolist())
    kp = k.view(T // page, page, d)                     # [pages, page, d]
    kmax, kmin = kp.max(1).values, kp.min(1).values     # 各 [pages, d]
    ub = (torch.clamp(q, min=0) * kmax + torch.clamp(q, max=0) * kmin).sum(-1)  # [pages] 上界（Quest/HKV）
    mean_score = kp.mean(1) @ q                         # [pages] 块均值（MoBA）
    res = []
    for sc in (ub, mean_score):
        chosen = set(torch.topk(sc, keep_pages).indices.tolist())
        hit_needles = sum(int(i) // page in chosen for i in needles)
        hit_top = sum(i // page in chosen for i in true_top) / 32
        res.append((hit_needles, hit_top))
    return res, len(true_top & set(needles.tolist()))


r0, n_in_top = one_trial(0)
print(f"  d={d} page={page} AMP={AMP}；随机选页的期望命中率 = {keep_pages/(T//page):.1%}")
print(f"  seed 0：精确 top-32 里有 {n_in_top} 根针，其余 {32-n_in_top} 个是碰巧分数高的普通 key")
print(f"  seed 0：top-32 召回 上界 {r0[0][1]:.2%} / 块均值 {r0[1][1]:.2%}；8 根针命中 上界 {r0[0][0]}/8 / 块均值 {r0[1][0]}/8")
trials = [one_trial(s)[0] for s in range(20)]
ub_n = sum(t[0][0] for t in trials) / 20
mn_n = sum(t[1][0] for t in trials) / 20
print(f"  20 个 seed 平均：8 根针命中 上界 {ub_n:.2f}/8，块均值 {mn_n:.2f}/8（随机选页约 {8*keep_pages/(T//page):.2f}/8）")
