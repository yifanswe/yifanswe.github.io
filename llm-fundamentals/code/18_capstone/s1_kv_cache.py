"""s1_kv_cache.py — 阶段 1：KV 缓存 decode 与无缓存 greedy 逐 token 一致，并测 tok/s。
需要先跑 s0_train.py。用法：python s1_kv_cache.py
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import load, load_text  # noqa: E402

torch.set_num_threads(4)


@torch.no_grad()
def greedy_nocache(m, prompt, n):
    idx = torch.tensor([prompt])                       # [1, P]
    for _ in range(n):
        logits, _ = m(idx)                             # 每步重算整段：[1, P+i, V]
        idx = torch.cat([idx, logits[:, -1].argmax(-1, keepdim=True)], 1)
    return idx[0, len(prompt):].tolist()


@torch.no_grad()
def greedy_cache(m, prompt, n):
    logits, cache = m.forward_cached(torch.tensor([prompt]), None, 0)   # prefill
    nxt = logits[:, -1].argmax(-1, keepdim=True)                         # [1, 1]
    out, lg = [nxt.item()], [logits[0, -1]]
    for i in range(n - 1):                                               # decode：每步 1 个 token
        logits, cache = m.forward_cached(nxt, cache, len(prompt) + i)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        out.append(nxt.item())
        lg.append(logits[0, -1])
    greedy_cache.logits = torch.stack(lg)                                # [n, V]，供逐位比较
    return out


def timed(f, *a):
    best, r = 1e9, None
    for _ in range(3):
        t = time.perf_counter()
        r = f(*a)
        best = min(best, time.perf_counter() - t)
    return r, best


if __name__ == "__main__":
    m = load("out/ckpt_mha.pt")
    text, enc, dec = load_text()
    prompt = enc(text[-2000:-2000 + 64])                # 验证集里的 64 个字符
    n = 192                                             # 64 + 192 = 256 = 位置表上限
    a, ta = timed(greedy_nocache, m, prompt, n)
    b, tb = timed(greedy_cache, m, prompt, n)
    same = sum(x == y for x, y in zip(a, b))
    print(f"prompt={len(prompt)} new={n}  逐 token 一致 {same}/{n}  -> {'PASS' if a == b else 'FAIL'}")
    print(f"no-cache {ta:.3f}s ({n / ta:.0f} tok/s)   kv-cache {tb:.3f}s ({n / tb:.0f} tok/s)   加速 {ta / tb:.2f}x")
    # 更严格：8 个不同 prompt，比较每一步的 logits（不只看 argmax）
    worst, ok = 0.0, 0
    for j in range(8):
        pr = enc(text[-20000 + 1500 * j:][:64])
        out = greedy_cache(m, pr, n)
        full, _ = m(torch.tensor([pr + out]))                      # 无缓存一次算整段 [1, 256, V]
        ref = full[0, len(pr) - 1:-1]                              # 位置 P-1..254 的 logits
        worst = max(worst, (ref - greedy_cache.logits).abs().max().item())
        ok += out == greedy_nocache(m, pr, n)
    print(f"8 个 prompt：token 序列完全一致 {ok}/8；logits 最大绝对误差 {worst:.2e}")
    print("样例输出：", repr(dec(b[:80])))
