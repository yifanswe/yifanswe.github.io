"""s3_serving.py — 阶段 3：分页 KV + 连续批处理 + chunked prefill，服务 48 个长度不一的请求。
对照：同一引擎 max_seqs=1（一次只服务一个请求，等价于没有批处理）。
验收：每个请求的输出与 s1 的单请求 greedy_cache 逐 token 一致。用法：python s3_serving.py
"""
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import BLOCK, Engine, Req, report  # noqa: E402
from model import load, load_text  # noqa: E402
from s1_kv_cache import greedy_cache  # noqa: E402

torch.set_num_threads(4)


def workload(enc, text, n=48, rate=40.0, seed=0, sys_prompt=None):
    rng = random.Random(seed)
    va = text[int(0.9 * len(text)):]
    reqs, t = [], 0.0
    for i in range(n):
        P = rng.randint(16, 160)
        s = rng.randrange(len(va) - P)
        prompt = enc(va[s:s + P])
        if sys_prompt is not None:
            prompt = sys_prompt + prompt[: rng.randint(8, 48)]
        new = rng.randint(16, min(96, 256 - len(prompt)))
        t += rng.expovariate(rate)                       # 泊松到达
        reqs.append(Req(i, prompt, new, arrival=t))
    return reqs


def clone(reqs):
    return [Req(r.rid, list(r.prompt), r.max_new, r.arrival) for r in reqs]


if __name__ == "__main__":
    m = load("out/ckpt_gqa.pt")
    text, enc, _ = load_text()
    base = workload(enc, text)
    P = [len(r.prompt) for r in base]
    G = [r.max_new for r in base]
    print(f"负载：{len(base)} 请求，prompt {min(P)}–{max(P)}（均值 {np.mean(P):.0f}），输出 {min(G)}–{max(G)}"
          f"（均值 {np.mean(G):.0f}），到达率 40 req/s；KV 池 96 块 × {BLOCK} = {96 * BLOCK} token")

    ref = {r.rid: greedy_cache(m, r.prompt, r.max_new) for r in base}

    res = {}
    for label, kw in [("无批处理 max_seqs=1", dict(max_seqs=1, token_budget=256)),
                      ("连续批处理 budget=128", dict(max_seqs=16, token_budget=128))]:
        e = Engine(m, num_blocks=96, **kw)
        reqs = clone(base)
        wall = e.run(reqs)
        res[label] = report(reqs, wall, e.stats, label)
        ok = sum(r.out == ref[r.rid] for r in reqs)
        st = e.stats
        print(f"    输出与单请求 greedy 一致 {ok}/{len(reqs)}；prefill {st['prefill_tok']} tok / decode {st['decode_tok']} tok；"
              f"峰值并发 {max(st['batch'])}")
        print(f"    块利用率（已写 KV / 已分配块容量）均值 {np.mean(st['util']):.1%}；"
              f"朴素连续分配（每请求预留 T=256）同一时刻利用率 {np.mean(st['naive_util']):.1%}")
    a, b = res.values()
    print(f"连续批处理 vs 无批处理：吞吐 {b['tput'] / a['tput']:.2f}x，TTFT p50 {a['ttft50']:.0f}→{b['ttft50']:.0f} ms，"
          f"ITL p50 {a['itl50']:.1f}→{b['itl50']:.1f} ms")
    # 突发负载：48 个请求几乎同时到达，看池子满时的行为
    burst = workload(enc, text, rate=5000.0)
    e = Engine(m, num_blocks=96, max_seqs=16, token_budget=128)
    reqs = clone(burst)
    wall = e.run(reqs)
    report(reqs, wall, e.stats, "突发到达 连续批处理")
    print(f"    输出一致 {sum(r.out == ref[r.rid] for r in reqs)}/48；峰值并发 {max(e.stats['batch'])}；"
          f"块利用率 {np.mean(e.stats['util']):.1%} vs 朴素 {np.mean(e.stats['naive_util']):.1%}")
    print(f"同一个 1536-token 池：朴素连续分配最多容纳 {96 * BLOCK // 256} 个请求（每个预留 256）")
