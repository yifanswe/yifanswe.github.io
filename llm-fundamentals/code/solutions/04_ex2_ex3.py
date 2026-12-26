"""04 练习 2、3 参考解答：KV 并发条数 + 投机解码最优 gamma。只打印。"""
GiB = 2**30


def kv_bytes_per_token(L_attn, H_kv, d_h, b):
    # 标准公式：L_attn x 2(K,V) x H_kv x d_h x b
    return L_attn * 2 * H_kv * d_h * b


# ---- 练习 2 ----
q3 = kv_bytes_per_token(36, 8, 128, 2)               # Qwen3-8B, BF16
free = 80e9 - 16.4e9                                  # H100 80 GB 去掉权重
per_seq = q3 * 32768
print(f"Qwen3-8B: {q3} B/token, 32K 一条 {per_seq/GiB:.2f} GiB, 可并发 {free/per_seq:.1f} 条")

q4_nvfp4 = 5.9 * 1024                                 # 2612.17856 报告的 NVFP4 KV（含 QSA 索引器）
gdn = 60 * 2**20                                      # 每序列 GDN 状态 60 MiB
pool = 80e9 - 39.7e9                                  # FP8 权重 39.7 GB
per = q4_nvfp4 * 40960 + gdn
print(f"Qwen4 NVFP4: 40960 token 一条 {per/GiB:.3f} GiB (KV {q4_nvfp4*40960/GiB:.3f} + GDN {gdn/GiB:.3f}), "
      f"不计引擎预留上限 {pool/per:.0f} 条（论文 vLLM 报告 138）")

# ---- 练习 3 ----
def speedup(a, g, c):
    return (1 - a ** (g + 1)) / ((1 - a) * (c * g + 1))

for c in (0.02, 0.1):
    for a in (0.6, 0.8, 0.9):
        best = max(range(1, 9), key=lambda g: speedup(a, g, c))
        row = " ".join(f"{speedup(a, g, c):.2f}" for g in range(1, 9))
        print(f"c={c:<4} alpha={a}: gamma=1..8 -> {row} | best gamma={best} ({speedup(a, best, c):.2f}x)")
