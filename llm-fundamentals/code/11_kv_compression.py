"""11_kv_compression.py — GQA、最小 MLA（含权重吸收与 MQA 模式，数值验证与非吸收版本相等）、最小 DSA（索引器 + top-k）、KV 大小计算器。

运行：python 11_kv_compression.py   （Apple Silicon 上几秒；优先 mps，回退 cpu）
"""
import math

import torch

torch.manual_seed(0)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------- 1. GQA：n_kv 组 K/V，被 n_q/n_kv 个 query 头共享 ----------------
def gqa_attention(x, Wq, Wk, Wv, Wo, n_q, n_kv, hd):
    # x: [B, S, D]；Wq: [D, n_q*hd]；Wk,Wv: [D, n_kv*hd]；Wo: [n_q*hd, D]
    B, S, _ = x.shape
    q = (x @ Wq).view(B, S, n_q, hd).transpose(1, 2)        # [B, n_q, S, hd]
    k = (x @ Wk).view(B, S, n_kv, hd).transpose(1, 2)       # [B, n_kv, S, hd]  ← 只缓存这个
    v = (x @ Wv).view(B, S, n_kv, hd).transpose(1, 2)       # [B, n_kv, S, hd]  ← 和这个
    rep = n_q // n_kv
    k = k.repeat_interleave(rep, dim=1)                       # [B, n_q, S, hd]（计算时广播，不存）
    v = v.repeat_interleave(rep, dim=1)
    mask = torch.full((S, S), float("-inf"), device=x.device).triu(1)
    att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(hd) + mask, -1)   # [B, n_q, S, S]
    return (att @ v).transpose(1, 2).reshape(B, S, n_q * hd) @ Wo            # [B, S, D]


def gqa_demo():
    D, hd, n_q = 512, 64, 8
    x = torch.randn(1, 16, D, device=DEV)
    for n_kv in (8, 2, 1):   # MHA / GQA / MQA
        W = [torch.randn(D, n_q * hd, device=DEV) / D**0.5,
             torch.randn(D, n_kv * hd, device=DEV) / D**0.5,
             torch.randn(D, n_kv * hd, device=DEV) / D**0.5,
             torch.randn(n_q * hd, D, device=DEV) / D**0.5]
        y = gqa_attention(x, *W, n_q, n_kv, hd)
        print(f"[GQA] n_q={n_q}, n_kv={n_kv}: out {tuple(y.shape)}，每 token 每层缓存 2*{n_kv}*{hd}={2*n_kv*hd} 个数")


# ---------------- 2. 最小 MLA（DeepSeek-V2/V3 结构，缩小尺寸） ----------------
class TinyMLA:
    def __init__(s, D=256, H=4, dc=64, dq=96, d_nope=32, d_rope=16, dv=32, dtype=torch.float64):
        r = lambda *sh: torch.randn(*sh, dtype=dtype) / math.sqrt(sh[0])
        s.H, s.dn, s.dr, s.dv = H, d_nope, d_rope, dv
        s.W_DKV = r(D, dc)                 # h -> c_KV（缓存）        [D, dc]
        s.W_UK = r(dc, H * d_nope)         # c_KV -> 每头 k_nope       [dc, H*dn]
        s.W_UV = r(dc, H * dv)             # c_KV -> 每头 v            [dc, H*dv]
        s.W_KR = r(D, d_rope)              # h -> 共享 RoPE key（缓存）[D, dr]
        s.W_DQ = r(D, dq)                  # h -> c_Q                  [D, dq]
        s.W_UQ = r(dq, H * d_nope)         # c_Q -> q_nope             [dq, H*dn]
        s.W_QR = r(dq, H * d_rope)         # c_Q -> q_rope             [dq, H*dr]
        s.W_O = r(H * dv, D)               #                           [H*dv, D]
        s.inv = 10000 ** (-torch.arange(0, d_rope, 2, dtype=dtype) / d_rope)

    def rope(s, x, pos):                   # x: [..., S, dr]
        a = pos[:, None] * s.inv
        c, si = a.cos(), a.sin()
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * c - x2 * si, x1 * si + x2 * c], -1).flatten(-2)

    def cache(s, h):                       # h: [S, D] -> 每 token 只存 dc + dr 个数
        pos = torch.arange(h.shape[0], dtype=h.dtype)
        return h @ s.W_DKV, s.rope(h @ s.W_KR, pos)       # [S, dc], [S, dr]

    def queries(s, h):
        pos = torch.arange(h.shape[0], dtype=h.dtype)
        cq = h @ s.W_DQ                                    # [S, dq]
        qn = (cq @ s.W_UQ).view(-1, s.H, s.dn).transpose(0, 1)                    # [H, S, dn]
        qr = s.rope((cq @ s.W_QR).view(-1, s.H, s.dr).transpose(0, 1), pos)       # [H, S, dr]
        return qn, qr

    def naive(s, h):
        """训练/prefill 写法：把 c_KV 展开成每头 K、V，再做普通多头注意力。"""
        S = h.shape[0]
        c, kr = s.cache(h)
        qn, qr = s.queries(h)
        kn = (c @ s.W_UK).view(S, s.H, s.dn).transpose(0, 1)          # [H, S, dn]
        v = (c @ s.W_UV).view(S, s.H, s.dv).transpose(0, 1)           # [H, S, dv]
        logits = qn @ kn.transpose(-1, -2) + qr @ kr.T                 # [H, S, S]
        return s._finish(logits, v=v)

    def absorbed(s, h):
        """推理/decode 写法：W_UK 吸收进 query，W_UV 吸收进输出；直接和 c_KV 做注意力，不展开 K/V。"""
        S = h.shape[0]
        c, kr = s.cache(h)
        qn, qr = s.queries(h)
        W_UK = s.W_UK.view(-1, s.H, s.dn).permute(1, 0, 2)            # [H, dc, dn]
        q_lat = qn @ W_UK.transpose(-1, -2)                            # [H, S, dc]  q_nope·W_UK^T
        logits = q_lat @ c.T + qr @ kr.T                               # [H, S, S]   对 c_KV 直接点积
        return s._finish(logits, c=c)

    def _finish(s, logits, v=None, c=None):
        S = logits.shape[-1]
        mask = torch.full((S, S), float("-inf"), dtype=logits.dtype).triu(1)
        p = torch.softmax(logits / math.sqrt(s.dn + s.dr) + mask, -1)  # [H, S, S]
        if v is not None:
            o = p @ v                                                  # [H, S, dv]
        else:
            o_lat = p @ c                                              # [H, S, dc] 先在潜空间加权
            W_UV = s.W_UV.view(-1, s.H, s.dv).permute(1, 0, 2)         # [H, dc, dv]
            o = o_lat @ W_UV                                           # [H, S, dv]（可再并入 W_O）
        return o.transpose(0, 1).reshape(S, -1) @ s.W_O               # [S, D]


def mla_demo():
    m = TinyMLA()
    h = torch.randn(32, 256, dtype=torch.float64)
    a, b = m.naive(h), m.absorbed(h)
    print(f"[MLA] 非吸收 vs 吸收：max|diff| = {(a-b).abs().max():.2e}（float64），输出 {tuple(a.shape)}")
    print(f"[MLA] 每 token 每层缓存 dc+dr = {64+16} 个数；同尺寸 MHA 需 2*H*hd = {2*4*32}")


def mqa_mode_demo():
    """MLA 的 MQA 模式：吸收后，缓存就是 1 个 KV 头、维度 dc+dr 的 MQA。K = [c_KV; k_R]，V = 同一缓存的前 dc 维。"""
    m = TinyMLA()
    h = torch.randn(32, 256, dtype=torch.float64)
    S = h.shape[0]
    c, kr = m.cache(h)                                                  # [S, dc], [S, dr]
    qn, qr = m.queries(h)
    W_UK = m.W_UK.view(-1, m.H, m.dn).permute(1, 0, 2)                  # [H, dc, dn]
    q = torch.cat([qn @ W_UK.transpose(-1, -2), qr], -1)[None]          # [B=1, H, S, dc+dr]  每个 query 头 dc+dr 维
    kv = torch.cat([c, kr], -1)[None, None]                              # [B=1, H_kv=1, S, dc+dr]  ← 唯一的缓存张量
    k, v = kv, kv[..., :c.shape[1]]                                      # K 用全部 dc+dr 维；V 只用前 dc 维（同一块显存）
    mask = torch.full((S, S), float("-inf"), dtype=h.dtype).triu(1)
    p = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(m.dn + m.dr) + mask, -1)   # [1, H, S, S]（K 在头维广播）
    o_lat = (p @ v)[0]                                                  # [H, S, dc]
    W_UV = m.W_UV.view(-1, m.H, m.dv).permute(1, 0, 2)                  # [H, dc, dv]
    out = (o_lat @ W_UV).transpose(0, 1).reshape(S, -1) @ m.W_O         # [S, D]
    print(f"[MQA 模式] q {tuple(q.shape)}，KV 缓存 {tuple(kv.shape)}，与非吸收版 max|diff| = {(out - m.naive(h)).abs().max():.2e}")


# ---------------- 4. DSA 最小实现：闪电索引器打分 + top-k + 只对选中条目做 MQA ----------------
def dsa_demo(T=2048, H=8, d=64, H_I=4, d_I=16, topk=128):
    """DeepSeek-V3.2 报告式 (1)(2)：I[t,s] = sum_j w[t,j] * ReLU(q_I[t,j]·k_I[s])；每个 query 取 top-k 个 s 做注意力。"""
    g = torch.Generator().manual_seed(0)
    q = torch.randn(H, T, d, generator=g, dtype=torch.float64)          # 主注意力 query [H, T, d]
    kv = torch.randn(T, d, generator=g, dtype=torch.float64)            # MQA：所有头共享的 KV 条目 [T, d]
    q_I = torch.randn(T, H_I, d_I, generator=g, dtype=torch.float64)    # 索引器 query [T, H_I, d_I]
    w_I = torch.randn(T, H_I, generator=g, dtype=torch.float64)         # 每个索引器头的权重 [T, H_I]
    k_I = torch.randn(T, d_I, generator=g, dtype=torch.float64)         # 索引器 key（所有索引器头共享）[T, d_I]
    I = torch.einsum("tjd,sd->tjs", q_I, k_I).relu()                     # [T, H_I, T]
    I = (w_I[:, :, None] * I).sum(1)                                     # [T, T]  索引分数
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    I = I.masked_fill(~causal, float("-inf"))
    idx = I.topk(topk, dim=-1).indices                                   # [T, topk]  每个 query 选中的位置
    # (a) 稀疏写法：gather 选中的条目，只算 topk 个分数
    kv_sel = kv[idx]                                                     # [T, topk, d]
    valid = torch.gather(causal, 1, idx)                                 # 前 topk 个 query 可选位置不足 topk，屏蔽无效项
    sc = torch.einsum("htd,tkd->htk", q, kv_sel) / math.sqrt(d)
    sc = sc.masked_fill(~valid, float("-inf"))
    o_sparse = torch.einsum("htk,tkd->htd", sc.softmax(-1), kv_sel)      # [H, T, d]
    # (b) 稠密参考：完整 T×T 分数 + 只放行 top-k 位置的掩码
    allow = torch.zeros(T, T, dtype=torch.bool).scatter(1, idx, True) & causal
    full = (q @ kv.T / math.sqrt(d)).masked_fill(~allow, float("-inf"))
    o_dense = full.softmax(-1) @ kv
    print(f"[DSA] T={T}, top-k={topk}: idx {tuple(idx.shape)}，kv_sel {tuple(kv_sel.shape)}，"
          f"稀疏 vs 掩码稠密 max|diff| = {(o_sparse - o_dense).abs().max():.2e}")
    print(f"[DSA] 核心注意力每 query 读 {topk} 条 KV（稠密为最多 {T} 条）；索引器每 query 仍要对全部 {T} 个 key 打分，"
          f"但每个 key 只有 d_I={d_I} 维、H_I={H_I} 个头")


# ---------------- 3. KV 大小计算器 ----------------
def kv_bytes_per_token(kind, layers, n_kv=None, hd=None, dc=None, dr=None, bytes_per=2.0):
    if kind in ("MHA", "GQA", "MQA"):
        return 2 * n_kv * hd * layers * bytes_per
    if kind == "MLA":
        return (dc + dr) * layers * bytes_per
    raise ValueError(kind)


# DeepSeek-V4-Pro 官方 config.json 的 compress_ratios（61 层 + 末尾 1 个 MTP 层）：
# 128=HCA，4=CSA，0=纯滑窗。https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json
DSV4_PRO_COMPRESS_RATIOS = [128, 128] + [4, 128] * 29 + [4, 0]


def dsv4_pro_estimate(ratios=DSV4_PRO_COMPRESS_RATIOS[:61], hd=512, rope=64, idx_dim=128, idx_bytes=0.5):
    """估算（作者按 config 推算，非报告数字）：DeepSeek-V4-Pro 长上下文下每 token 平均 KV 字节。
    层序取自官方 config 的 compress_ratios（前 61 项 = 61 个主干层：30 层 CSA、31 层 HCA）；
    KV 条目 head_dim=512，K=V 共享（1 个 KV 头）；报告 2.3.4 节：RoPE 64 维 BF16、其余 FP8；
    indexer key 128 维，按 FP4=0.5 字节计（报告说 indexer QK 路径做了 FP4 量化感知训练；
    官方参考推理代码 inference/model.py 里 indexer key 和 KV 条目实际都以 BF16 张量存放，生产内核才用低精度）；
    每层滑窗 128 个未压缩 token 是每请求常数，1M 下可忽略。"""
    entry = rope * 2 + (hd - rope) * 1                     # 576 字节/条目
    n_csa = sum(r == 4 for r in ratios)                    # 30
    n_hca = sum(r == 128 for r in ratios)                  # 31
    csa = (entry + idx_dim * idx_bytes) / 4                # 每 4 个 token 一条 KV + 一条 indexer key
    hca = entry / 128                                      # 每 128 个 token 一条 KV
    return n_csa * csa + n_hca * hca, n_csa, n_hca


def calculator():
    rows = [
        ("Llama-3.1-8B  GQA  BF16", kv_bytes_per_token("GQA", 32, n_kv=8, hd=128)),
        ("Llama-3.1-8B  若为MHA BF16", kv_bytes_per_token("MHA", 32, n_kv=32, hd=128)),
        ("Llama-3.1-8B  GQA  FP8", kv_bytes_per_token("GQA", 32, n_kv=8, hd=128, bytes_per=1)),
        ("DeepSeek-V3   MLA  BF16", kv_bytes_per_token("MLA", 61, dc=512, dr=64)),
        # 若展开成 MHA：K 每头 128(nope)+64(rope)=192 维，V 每头 128 维，128 头
        ("DeepSeek-V3   若为MHA BF16", 128 * (192 + 128) * 61 * 2),
        # Qwen4-35B-A3B：40 层中只有 10 层全注意力有 KV，2 个 KV 头 × 256 维（arXiv 2612.17856）
        ("Qwen4-35B-A3B 10层注意力 BF16", kv_bytes_per_token("GQA", 10, n_kv=2, hd=256)),
    ]
    v4, n_csa, n_hca = dsv4_pro_estimate()
    rows.append((f"DeepSeek-V4-Pro 估算({n_csa}CSA+{n_hca}HCA)", v4))
    base = kv_bytes_per_token("GQA", 61, n_kv=8, hd=128)  # 报告的比较基线：BF16 GQA8、head_dim 128（取同样 61 层）
    rows.append(("61 层 BF16 GQA8 基线", base))
    print("[KV 计算器] 每 token 字节数 / 1M token 总量")
    for name, b in rows:
        print(f"   {name:<34} {b:>12,.0f} B/token   {b*2**20/2**30:>8.1f} GiB / 1M tokens")
    print(f"   V4-Pro 估算 / GQA8 基线 = {v4/base:.2%}（报告 2.3.4 节：约 2%）")


if __name__ == "__main__":
    print("device:", DEV)
    gqa_demo()
    mla_demo()
    mqa_mode_demo()
    dsa_demo()
    calculator()
