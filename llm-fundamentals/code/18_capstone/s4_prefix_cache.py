"""s4_prefix_cache.py — 阶段 4：前缀缓存。48 个请求共享同一段 96-token 系统提示（6 个整块）。
命中率 = 从缓存直接复用的 prompt token / 全部 prompt token。用法：python s4_prefix_cache.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import Engine, report  # noqa: E402
from model import load, load_text  # noqa: E402
from s1_kv_cache import greedy_cache  # noqa: E402
from s3_serving import clone, workload  # noqa: E402

torch.set_num_threads(4)
m = load("out/ckpt_gqa.pt")
text, enc, _ = load_text()
system = enc(text[:96])                         # 共享前缀：语料开头 96 个字符 = 6 块
base = workload(enc, text, sys_prompt=system, seed=1)
ref = {r.rid: greedy_cache(m, r.prompt, r.max_new) for r in base}
print(f"负载：48 请求，prompt = 96 共享 + 8–48 私有，均值 {np.mean([len(r.prompt) for r in base]):.0f}")
for pc in (False, True):
    e = Engine(m, num_blocks=96, max_seqs=16, token_budget=128, prefix_cache=pc)
    reqs = clone(base)
    wall = e.run(reqs)
    st = e.stats
    report(reqs, wall, st, f"前缀缓存 {'开' if pc else '关'}")
    print(f"    命中率 {st['hit_tok'] / st['prompt_tok']:.1%}（{st['hit_tok']}/{st['prompt_tok']} prompt token）；"
          f"实际 prefill 计算 {st['prefill_tok']} tok；输出一致 {sum(r.out == ref[r.rid] for r in reqs)}/48")
