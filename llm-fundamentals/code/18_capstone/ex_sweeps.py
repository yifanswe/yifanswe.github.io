"""ex_sweeps.py — 动手练习 1–3 的参考解答：块大小、token 预算、优先级抢占。
用法：python ex_sweeps.py   （需要先跑 s0_train.py；本机约 30 秒）
"""
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine  # noqa: E402
from engine import Engine  # noqa: E402
from model import load, load_text  # noqa: E402
from s1_kv_cache import greedy_cache  # noqa: E402
from s3_serving import clone, workload  # noqa: E402

torch.set_num_threads(4)
m = load("out/ckpt_gqa.pt")
text, enc, _ = load_text()
w3 = workload(enc, text)
w4 = workload(enc, text, sys_prompt=enc(text[:96]), seed=1)
ref = {}


def run(base, **kw):
    e = Engine(m, **kw)
    reqs = clone(base)
    wall = e.run(reqs)
    for r in reqs:
        if (id(base), r.rid) not in ref:
            ref[(id(base), r.rid)] = greedy_cache(m, r.prompt, r.max_new)
    ok = sum(r.out == ref[(id(base), r.rid)] for r in reqs)
    ttft = np.array([r.t_tokens[0] - r.arrival for r in reqs]) * 1e3
    itl = np.concatenate([np.diff(r.t_tokens) for r in reqs]) * 1e3
    return e, reqs, ok, ttft, itl, wall


print("== 练习 1：块大小（池总容量固定 1536 token）")
for bs in (8, 16, 32):
    engine.BLOCK = bs
    e, _, ok, *_ = run(w3, num_blocks=1536 // bs)
    e4, _, ok4, *_ = run(w4, num_blocks=1536 // bs, prefix_cache=True)
    print(f"BLOCK={bs:2d}  s3 负载块利用率 {np.mean(e.stats['util']):.1%}  抢占 {e.stats['preempt']}  一致 {ok}/48 | "
          f"s4 命中率 {e4.stats['hit_tok'] / e4.stats['prompt_tok']:.1%}  一致 {ok4}/48")
engine.BLOCK = 16

print("== 练习 2：token 预算")
for b in (32, 128, 512):
    e, _, ok, ttft, itl, wall = run(w3, num_blocks=96, token_budget=b)
    print(f"budget={b:3d}  TTFT p50 {np.percentile(ttft, 50):5.1f} ms  ITL p50 {np.percentile(itl, 50):.1f} ms "
          f"p99 {np.percentile(itl, 99):5.1f} ms  steps {e.stats['steps']}  一致 {ok}/48")


print("== 练习 3：优先级抢占（8 个高优先级 + 40 个低优先级，突发到达）")


class PrioEngine(Engine):
    def schedule(self):
        self.waiting.sort(key=lambda r: (-r.priority, r.arrival))
        orig = self.running
        # 把 running 按优先级排序，使 pop() 弹出的是优先级最低、最晚到达的请求
        self.running = sorted(orig, key=lambda r: (-r.priority, r.arrival))
        return super().schedule()


burst = workload(enc, text, rate=5000.0)
rng = random.Random(3)
hi = set(rng.sample(range(48), 8))
for r in burst:
    r.priority = 1 if r.rid in hi else 0
for name, cls in (("FCFS", Engine), ("priority", PrioEngine)):
    base = burst
    e = cls(m, num_blocks=96)
    reqs = clone(base)
    for r in reqs:
        r.priority = 1 if r.rid in hi else 0
    e.run(reqs)
    ok = sum(r.out == greedy_cache(m, r.prompt, r.max_new) for r in reqs)
    t = {k: np.array([(r.t_tokens[0] - r.arrival) * 1e3 for r in reqs if (r.rid in hi) == k]) for k in (True, False)}
    print(f"{name:8s} 高优先级 TTFT p99 {np.percentile(t[True], 99):6.0f} ms  低优先级 p99 {np.percentile(t[False], 99):6.0f} ms  "
          f"抢占 {e.stats['preempt']}  一致 {ok}/48")
