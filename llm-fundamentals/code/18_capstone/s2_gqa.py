"""s2_gqa.py — 阶段 2：GQA（H_kv < H）。用规范公式算每 token KV 字节，并和实际缓存张量字节数对账。
每 token KV 字节 = L_attn × 2 × H_kv × d_h × b（第 04 篇）。用法：python s2_gqa.py
"""
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import load, load_text  # noqa: E402
from s1_kv_cache import greedy_cache  # noqa: E402

torch.set_num_threads(4)
text, enc, _ = load_text()
data = torch.tensor(enc(text))
va = data[int(0.9 * len(data)):]


def kv_bytes_formula(c, b):
    return c.L * 2 * c.H_kv * c.d_h * b


@torch.no_grad()
def val_loss(m, n=40, T=256):
    g = torch.Generator().manual_seed(123)
    ix = torch.randint(len(va) - T - 1, (n,), generator=g)
    x = torch.stack([va[i:i + T] for i in ix])
    y = torch.stack([va[i + 1:i + 1 + T] for i in ix])
    return m(x, y)[1].item()


prompt = enc(text[-2000:-1936])
for name in ("mha", "gqa"):
    m = load(f"out/ckpt_{name}.pt")
    c = m.c
    f = kv_bytes_formula(c, 4)                                     # fp32，b=4
    _, cache = m.forward_cached(torch.tensor([prompt]), None, 0)   # 64 个 token 的缓存
    real = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in cache) / len(prompt)
    t = time.perf_counter()
    greedy_cache(m, prompt, 192)
    dt = time.perf_counter() - t
    print(f"[{name}] L={c.L} H={c.H} H_kv={c.H_kv} d_h={c.d_h}  公式 {c.L}x2x{c.H_kv}x{c.d_h}x4 = {f} B/token  "
          f"实测缓存 {real:.0f} B/token  val_loss={val_loss(m):.3f}  decode {192 / dt:.0f} tok/s")

# 同一公式放大到 Qwen3-8B（config.json：36 层、8 个 KV 头、head_dim 128，BF16）
q = 36 * 2 * 8 * 128 * 2
q_mha = 36 * 2 * 32 * 128 * 2
print(f"Qwen3-8B: {q} B/token = {q / 1024:.0f} KiB；若用 MHA（H_kv=32）为 {q_mha / 1024:.0f} KiB，GQA 省 {q_mha / q:.0f} 倍")
print(f"  32K 上下文单序列 KV = {q * 32768 / 2**30:.2f} GiB（GQA） vs {q_mha * 32768 / 2**30:.2f} GiB（MHA）")
