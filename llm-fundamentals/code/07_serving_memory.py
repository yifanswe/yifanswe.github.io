"""推理显存账本：Qwen4-35B-A3B 在单卡 H100 上能放多少条序列。

纯算术，不需要 GPU。所有输入都来自：
  - Qwen4-35B-A3B config.json（huggingface.co/Qwen/Qwen4-35B-A3B）
  - 部署分析论文 arXiv 2612.17856 表 1、第 5.2 节（H100 NVL 上的 vLLM 实测）
  - vLLM 源码 vllm/config/compilation.py（model runner V2 的解码 CUDA graph 请求数网格）
用法：python 07_serving_memory.py   （结果写到 ./out/07_serving_memory.txt）
"""
import math
import os

MiB, GiB = 2**20, 2**30

# ---------- 1. 来自 config.json 的结构参数 ----------
L_TOTAL = 40
L_GDN = 30            # layer_types 里 "linear_attention" 的个数
L_ATTN = 10           # "full_attention"（QSA）个数
GDN_V_HEADS = 32      # linear_num_value_heads：每个 V 头一块状态矩阵
GDN_DK = 128          # linear_key_head_dim
GDN_DV = 128          # linear_value_head_dim
GDN_K_HEADS = 16      # linear_num_key_heads
CONV_K = 4            # linear_conv_kernel_dim
H_KV, D_H = 2, 256    # num_key_value_heads, head_dim
IDX_DIM, IDX_RATIO = 128, 4   # indexer_head_dim, indexer_compress_ratio（1 个共享 key 头）


def gdn_state_bytes(b=4):
    # 每层每个 V 头一块 [d_k, d_v] 矩阵；FP32（config: mamba_ssm_dtype=float32）
    return L_GDN * GDN_V_HEADS * GDN_DK * GDN_DV * b


def conv_state_bytes(b=2):
    # 短卷积要记住最近 CONV_K-1 个 token 的 q/k/v 投影；dtype 取 BF16 是本脚本的假设
    conv_dim = 2 * GDN_K_HEADS * GDN_DK + GDN_V_HEADS * GDN_DV
    return L_GDN * conv_dim * (CONV_K - 1) * b


def kv_bytes_per_token(kv_b, idx_b=1.0):
    # 规范公式：L_attn × 2 × H_kv × d_h × b，再加 QSA 索引器的压缩键（每 4 token 一条，FP8）
    kv = L_ATTN * 2 * H_KV * D_H * kv_b
    idx = L_ATTN * IDX_DIM * idx_b / IDX_RATIO
    return kv, idx


def _walk_grid(limit, step):
    # 照抄 vllm/config/compilation.py 的 _walk_grid：从 1 开始，每次跳到
    # "不超过 step(size) 的最大 2 的幂" 的下一个倍数，最后补上 limit
    grid, size = [], 1
    while size < limit:
        grid.append(size)
        stride = 1 << max(0, math.floor(math.log2(max(1.0, step(size)))))
        size = (size // stride + 1) * stride
    return [*grid, limit] if limit else []


def cudagraph_sizes(max_requests=512):
    # model runner V2 的解码图请求数网格（decode_cudagraph_capture_grid）：
    # 1..6 逐个，之后步长 = 不超过 0.65 * n^(2/3) 的最大 2 的幂。
    # 非 SM100 GPU（如 H100）默认上限 = 默认 max_cudagraph_capture_size 512 能装下的请求数
    return _walk_grid(max_requests, lambda n: 0.65 * n ** (2 / 3))


def pad_to_graph(n, sizes):
    return next(s for s in sizes if s >= n)


def main(out):
    p = lambda *a: print(*a, file=out) or print(*a)
    s = gdn_state_bytes()
    p(f"[GDN 状态] {L_GDN} 层 x {GDN_V_HEADS} 头 x {GDN_DK} x {GDN_DV} x 4 B = {s:,} B = {s / MiB:.1f} MiB / 序列")
    p(f"           BF16 时 {gdn_state_bytes(2) / MiB:.1f} MiB；短卷积状态(BF16 假设) {conv_state_bytes() / MiB:.2f} MiB")
    # NVFP4：每 16 个 4-bit 元素 + 1 个 FP8 scale = 4.5 bit/元素
    for name, kb in [("BF16", 2.0), ("FP8", 1.0), ("NVFP4", 4.5 / 8)]:
        kv, idx = kv_bytes_per_token(kb)
        p(f"[KV/token] {name:5s}: KV {kv:,.0f} B + 索引器键 {idx:.0f} B = {kv + idx:,.0f} B"
          f" -> 每 1K token {(kv + idx) * 1024 / MiB:.1f} MiB")

    # ---------- 2. 用论文 H100 NVL 实测反推“非权重、非 KV”的开销 ----------
    nvl_visible = 95830 * MiB          # 论文：95,830 MiB 可见
    other_proc = 1.0e9                 # 论文：机主的空闲进程约占 1.0 GB
    weights = 39.7e9                   # 论文表 1：GPU 上 FP8 权重（n-gram 表在主机内存）
    pool_nvl = 49.9 * GiB              # 论文 5.2：vLLM 的 KV+状态池
    overhead = nvl_visible - other_proc - weights - pool_nvl
    p(f"\n[反推] H100 NVL: 可见 {nvl_visible / GiB:.2f} GiB - 其他进程 {other_proc / GiB:.2f}"
      f" - 权重 {weights / GiB:.2f} - KV/状态池 {pool_nvl / GiB:.2f} = 其余 {overhead / GiB:.2f} GiB"
      " (激活/临时缓冲 + CUDA graph + 通信缓冲 + 安全余量，论文未拆分)")
    tok_nomtp, tok_mtp = 5.65e6, 3.01e6
    p(f"[反推] vLLM 自报容量：无 MTP {pool_nvl / tok_nomtp / 1024:.1f} KiB/token，"
      f"MTP-3 {pool_nvl / tok_mtp / 1024:.1f} KiB/token（解析值 NVFP4 只有 "
      f"{sum(kv_bytes_per_token(4.5 / 8)) / 1024:.1f} KiB：状态页对齐和草稿模型缓存也算在池里）")

    # ---------- 3. 换到 H100 SXM 80GB（nvidia-smi 显示 81,559 MiB） ----------
    total = 81559 * MiB
    pool = total - weights - overhead
    p(f"\n[H100 80GB 账本] 总 {total / GiB:.2f} GiB = 权重 {weights / GiB:.2f} + 其余开销 {overhead / GiB:.2f}"
      f"(沿用 NVL 反推值) + KV/状态池 {pool / GiB:.2f} GiB")
    p(f"{'上下文 T':>9} {'KV 精度':>6} {'每序列 MiB':>10} {'最多序列':>8}")
    for T in [2048, 8192, 32768, 131072]:
        for name, kb in [("BF16", 2.0), ("NVFP4", 4.5 / 8)]:
            per_seq = s + T * sum(kv_bytes_per_token(kb))
            p(f"{T:>9} {name:>6} {per_seq / MiB:>10.1f} {int(pool // per_seq):>8}")
    p("（解析下界：vLLM 实际按页对齐，NVL 上实测每 token 成本是解析值的 1.6–2.9 倍）")

    # ---------- 4. CUDA graph 按批大小分桶 ----------
    sizes = cudagraph_sizes()
    p(f"\n[CUDA graph] model runner V2 解码图默认 {len(sizes)} 个请求数：{sizes[:8]} ... {sizes[-3:]}")
    for n in [3, 7, 37, 130, 257, 513]:
        if n <= sizes[-1]:
            g = pad_to_graph(n, sizes)
            p(f"  解码批 {n:>3} 条 -> 用 {g:>3} 的图，填充 {g - n} 条空位（浪费 {(g - n) / g:.1%}）")
        else:
            p(f"  解码批 {n:>3} 条 -> 超过解码图上限 {sizes[-1]}，没有可用的解码图")


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)
    with open("out/07_serving_memory.txt", "w") as f:
        main(f)
