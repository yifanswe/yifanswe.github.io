"""s0_train.py — 训练两个小检查点：MHA（H=H_kv=4）和 GQA（H=4, H_kv=1，即 MQA 极端），其余完全相同。
输出 ./out/ckpt_mha.pt、./out/ckpt_gqa.pt。用法：python s0_train.py [--steps 800]
"""
import argparse
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT, Cfg, load_text, save  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=500)
p.add_argument("--batch", type=int, default=16)
args = p.parse_args()
dev = "cpu"   # 本机实测：这么小的模型 CPU（0.15 s/步）比 MPS（0.18 s/步）还快
os.makedirs("out", exist_ok=True)

text, enc, _ = load_text()
data = torch.tensor(enc(text))
n = int(0.9 * len(data))
tr, va = data[:n], data[n:]
T = 256


def batch(d, g):
    ix = torch.randint(len(d) - T - 1, (args.batch,), generator=g)
    x = torch.stack([d[i:i + T] for i in ix])
    y = torch.stack([d[i + 1:i + 1 + T] for i in ix])
    return x.to(dev), y.to(dev)


for name, hkv in [("mha", 4), ("gqa", 1)]:
    torch.manual_seed(0)
    m = GPT(Cfg(V=65, D=128, H=4, H_kv=hkv, L=4, T=T)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.1)
    g = torch.Generator().manual_seed(0)
    t0 = time.time()
    for s in range(args.steps):
        lr = 2e-3 * min(1, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * s / args.steps))
        for pg in opt.param_groups:
            pg["lr"] = lr
        _, loss = m(*batch(tr, g))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    m.eval()
    gv = torch.Generator().manual_seed(1)
    with torch.no_grad():
        vl = sum(m(*batch(va, gv))[1].item() for _ in range(20)) / 20
    nparam = sum(q.numel() for q in m.parameters())
    print(f"[{name}] H=4 H_kv={hkv} params={nparam:,}  steps={args.steps}  val_loss={vl:.3f}  "
          f"train_time={time.time() - t0:.1f}s")
    save(m.cpu(), f"out/ckpt_{name}.pt")
