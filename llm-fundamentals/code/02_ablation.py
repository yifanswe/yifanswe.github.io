"""02_ablation.py — 最小基线（bigram）与逐个加零件的消融

同一份 tiny Shakespeare、同一字符级分词、同一训练循环（AdamW、预热+余弦、梯度裁剪），
依次训练：
  bigram       : 词嵌入 + 输出头，没有位置、没有注意力（只看当前字符猜下一个）
  +attn        : 加位置嵌入 + 4 层注意力（带残差和 RMSNorm，没有 MLP）
  +attn+mlp    : 完整模型（= 02_gpt.py 的结构）
  完整-残差     : 去掉残差
  完整-norm    : 去掉全部 RMSNorm（含最终 norm）

用法：python 02_ablation.py [--steps 300]     （Apple Silicon 上约 4 分钟）
结果写到 ./out/02_ablation.txt
"""
import argparse
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=300)
p.add_argument("--bigram_steps", type=int, default=2000)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
device = "mps" if torch.backends.mps.is_available() else "cpu"
B, T, D, H, L, LR = 32, 128, 192, 6, 4, 1e-3

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tinyshakespeare.txt")
text = open(path, encoding="utf-8").read()
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
n = int(0.9 * len(data)); train_data, val_data = data[:n], data[n:]


def get_batch(split, g):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T - 1, (B,), generator=g)
    x = torch.stack([d[i:i + T] for i in ix])            # [B, T]
    y = torch.stack([d[i + 1:i + 1 + T] for i in ix])    # [B, T]
    return x.to(device), y.to(device)


class RMSNorm(nn.Module):
    def __init__(self, d, on=True):
        super().__init__(); self.on = on; self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):                                # x: [B, T, D]
        if not self.on:
            return x
        return x * x.pow(2).mean(-1, keepdim=True).add(1e-5).rsqrt() * self.weight


class Block(nn.Module):
    def __init__(self, mlp, res, norm):
        super().__init__()
        self.mlp_on, self.res = mlp, res
        self.n1, self.n2 = RMSNorm(D, norm), RMSNorm(D, norm)
        self.qkv, self.proj = nn.Linear(D, 3 * D, bias=False), nn.Linear(D, D, bias=False)
        if mlp:                                          # SwiGLU，中间维度 ff=512
            ff = 512
            self.wg, self.wu, self.wd = nn.Linear(D, ff, bias=False), nn.Linear(D, ff, bias=False), nn.Linear(ff, D, bias=False)

    def attn(self, x):                                   # x: [B, T, D]
        Bq, Tq, _ = x.shape
        q, k, v = (t.view(Bq, Tq, H, D // H).transpose(1, 2) for t in self.qkv(x).split(D, -1))  # [B,H,T,d_h]
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(o.transpose(1, 2).reshape(Bq, Tq, D))

    def forward(self, x):
        a = self.attn(self.n1(x)); x = x + a if self.res else a
        if self.mlp_on:
            m = self.wd(F.silu(self.wg(self.n2(x))) * self.wu(self.n2(x))); x = x + m if self.res else m
        return x


class Model(nn.Module):
    def __init__(self, blocks, mlp=True, res=True, norm=True):
        super().__init__()
        self.tok = nn.Embedding(V, D); self.pos = nn.Embedding(T, D) if blocks else None
        self.blocks = nn.ModuleList(Block(mlp, res, norm) for _ in range(L if blocks else 0))
        self.nf = RMSNorm(D, norm and blocks)
        self.head = nn.Linear(D, V, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, y):                           # idx, y: [B, T]
        x = self.tok(idx)                                # [B, T, D]
        if self.pos is not None:
            x = x + self.pos(torch.arange(idx.shape[1], device=device))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.nf(x))                   # [B, T, V]
        return F.cross_entropy(logits.view(-1, V), y.view(-1))


def run(name, model, steps):
    torch.manual_seed(args.seed); model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
    g = torch.Generator().manual_seed(args.seed); t0 = time.time()
    for s in range(steps):
        lr = LR * min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * s / steps))
        for pg in opt.param_groups: pg["lr"] = lr
        loss = model(*get_batch("train", g))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    model.eval(); ge = torch.Generator().manual_seed(123)
    with torch.no_grad():
        val = sum(model(*get_batch("val", ge)).item() for _ in range(50)) / 50
    nparam = sum(q.numel() for q in model.parameters())
    line = f"{name:10s}\t 参数 {nparam:>9,}  步数 {steps:5d}  val {val:.3f}  {time.time()-t0:6.1f}s"
    print(line, flush=True); return line


torch.manual_seed(args.seed)
lines = [f"device={device} V={V}  ln(V)={math.log(V):.3f}"]
print(lines[0])
lines.append(run("bigram", Model(False), args.bigram_steps))
lines.append(run("bigram", Model(False), args.steps))
lines.append(run("+attn", Model(True, mlp=False), args.steps))
lines.append(run("+attn+mlp", Model(True), args.steps))
lines.append(run("完整-残差", Model(True, res=False), args.steps))
lines.append(run("完整-norm", Model(True, norm=False), args.steps))
os.makedirs("out", exist_ok=True)
open("out/02_ablation.txt", "w").write("\n".join(lines) + "\n")
