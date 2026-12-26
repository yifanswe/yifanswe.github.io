"""s5_roofline.py — 阶段 5：用第 05 篇的带宽模型预测 decode tok/s（估算，不是实测）。
单请求 decode 每步要把权重（和已有 KV）从显存读一遍：tok/s 上限 ≈ 带宽 / 每 token 读取字节。
先在本机对玩具模型做\"预测 vs 实测\"，再把同一结构放大到 Qwen3-8B @ H100。用法：python s5_roofline.py
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import load, load_text  # noqa: E402
from s1_kv_cache import greedy_cache  # noqa: E402

torch.set_num_threads(4)


def decode_bytes(V, D, L, H, H_kv, d_h, ff, b, ctx):
    """每生成 1 个 token 读取的字节：线性层权重 + 输出层 + 上下文 KV（embedding 只查一行，忽略）"""
    attn = D * H * d_h + 2 * D * H_kv * d_h + H * d_h * D
    mlp = 3 * D * ff
    weights = (L * (attn + mlp) + D * V) * b
    kv = L * 2 * H_kv * d_h * b * ctx                 # 规范 KV 公式 × 上下文长度
    return weights, kv


# ---- 本机：玩具模型（fp32，CPU）----
a = torch.empty(64 * 2**20 // 4)
t = time.perf_counter()
for _ in range(10):
    a.sum()
bw = 10 * a.numel() * 4 / (time.perf_counter() - t)
m = load("out/ckpt_gqa.pt")
c = m.c
ff = m.blocks[0].mlp.w_up.out_features
w, kv = decode_bytes(c.V, c.D, c.L, c.H, c.H_kv, c.d_h, ff, 4, 160)
_, enc, _ = load_text()
prompt = enc("ROMEO:\n" * 9)[:64]
greedy_cache(m, prompt, 32)
t = time.perf_counter()
greedy_cache(m, prompt, 192)
meas = 192 / (time.perf_counter() - t)
pred = bw / (w + kv)
print(f"[本机 CPU] 测得读带宽 {bw / 1e9:.0f} GB/s；玩具模型每 token 读 {(w + kv) / 1e6:.2f} MB"
      f" -> 带宽上限 {pred:,.0f} tok/s；实测 {meas:,.0f} tok/s（{meas / pred:.1%}）")
print(f"           实测每步 {1e3 / meas:.2f} ms，带宽下限只需 {1e3 / pred:.3f} ms：时间几乎全花在算子调度/Python 开销")

# ---- 放大到 Qwen3-8B（config.json）@ H100 SXM ----
q = dict(V=151936, D=4096, L=36, H=32, H_kv=8, d_h=128, ff=12288, b=2)
for ctx in (640, 8192, 32768):
    w, kv = decode_bytes(**q, ctx=ctx)
    for name, B in (("H100 规格 3.35 TB/s", 3.35e12), ("H100 实测 3.04 TB/s", 3.044e12)):
        print(f"[Qwen3-8B BF16, ctx={ctx:5d}] 权重 {w / 1e9:.2f} GB + KV {kv / 1e9:.3f} GB  {name}: "
              f"上限 {B / (w + kv):.0f} tok/s（{(w + kv) / B * 1e3:.2f} ms/token）")
print("公开实测（第三方，vLLM 0.27.1，H100 SXM，128 进 / 1024 出，并发 1）：149.9 tok/s，6.63 ms/token")
w, kv = decode_bytes(**q, ctx=640)
print(f"  -> 实测 / 规格带宽上限 = {149.9 / (3.35e12 / (w + kv)):.0%}")
