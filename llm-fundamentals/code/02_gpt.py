"""02_gpt.py — 单文件最小 GPT（现代写法：pre-norm + RMSNorm + SwiGLU + 手写因果注意力）

用法（Apple Silicon 上默认约 5 分钟；--steps 300 约 1 分钟）：
    python 02_gpt.py                    # 默认配置训练并采样
    python 02_gpt.py --heads 1          # 练习：改头数
    python 02_gpt.py --no-residual      # 练习：去掉残差
    python 02_gpt.py --no-scale         # 练习：去掉 1/sqrt(d)
    python 02_gpt.py --steps 300        # 快速试跑

数据：data/tinyshakespeare.txt（约 1.1 MB，公有领域的莎士比亚文本），字符级分词。
"""
import argparse
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--d_model", type=int, default=192)
p.add_argument("--heads", type=int, default=6)
p.add_argument("--layers", type=int, default=4)
p.add_argument("--seq", type=int, default=128)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--steps", type=int, default=2000)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--no-residual", action="store_true")
p.add_argument("--no-scale", action="store_true")
p.add_argument("--mlp", choices=["swiglu", "gelu"], default="swiglu")   # 练习 4
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

torch.manual_seed(args.seed)
device = "mps" if torch.backends.mps.is_available() else "cpu"

# ---------------- 1. 分词：字符级 ----------------
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tinyshakespeare.txt")
text = open(path, encoding="utf-8").read()
chars = sorted(set(text))
V = len(chars)                                   # 词表大小（vocab size）
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
print(f"device={device}  chars={len(text):,}  vocab={V}  train_tokens={n:,}")


def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - args.seq - 1, (args.batch,))
    x = torch.stack([d[i:i + args.seq] for i in ix])           # x: [B, T]
    y = torch.stack([d[i + 1:i + 1 + args.seq] for i in ix])   # y: [B, T]，右移一位
    return x.to(device), y.to(device)


# ---------------- 2. 模块 ----------------
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))   # d 个参数，没有 bias

    def forward(self, x):                            # x: [B, T, d]
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


def attention_by_hand(q, k, v, scale=True):
    """q,k,v: [B, H, T, hd] -> out: [B, H, T, hd]"""
    T, hd = q.shape[-2], q.shape[-1]
    scores = q @ k.transpose(-2, -1)                 # [B, H, T, T]
    if scale:
        scores = scores / math.sqrt(hd)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), 1)  # 上三角=未来
    scores = scores.masked_fill(mask, float("-inf"))
    w = scores.softmax(dim=-1)                       # [B, H, T, T]，每行和为 1
    return w @ v                                     # [B, H, T, hd]


class CausalSelfAttention(nn.Module):
    def __init__(self, d, H):
        super().__init__()
        assert d % H == 0
        self.H, self.hd = H, d // H
        self.qkv = nn.Linear(d, 3 * d, bias=False)   # 3d^2 参数
        self.proj = nn.Linear(d, d, bias=False)      # d^2 参数

    def forward(self, x):                            # x: [B, T, d]
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)       # 各 [B, T, d]
        # 拆头：[B, T, d] -> [B, T, H, hd] -> [B, H, T, hd]
        q, k, v = (t.view(B, T, self.H, self.hd).transpose(1, 2) for t in (q, k, v))
        o = attention_by_hand(q, k, v, scale=not args.no_scale)   # [B, H, T, hd]
        o = o.transpose(1, 2).contiguous().view(B, T, d)          # 合头：[B, T, d]
        return self.proj(o)


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.w_gate = nn.Linear(d, hidden, bias=False)
        self.w_up = nn.Linear(d, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d, bias=False)   # 共 3*d*hidden 参数

    def forward(self, x):                                # x: [B, T, d]
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))   # 中间 [B, T, hidden]


class Block(nn.Module):
    def __init__(self, d, H, hidden):
        super().__init__()
        self.norm1, self.attn = RMSNorm(d), CausalSelfAttention(d, H)
        if args.mlp == "gelu":                       # 练习 4：GPT-2 式 MLP，d -> 4d -> d，参数 8d^2
            self.norm2, self.mlp = RMSNorm(d), nn.Sequential(
                nn.Linear(d, 4 * d, bias=False), nn.GELU(), nn.Linear(4 * d, d, bias=False))
        else:
            self.norm2, self.mlp = RMSNorm(d), SwiGLU(d, hidden)

    def forward(self, x):                            # pre-norm：先归一化再进子层
        if args.no_residual:
            x = self.attn(self.norm1(x))
            return self.mlp(self.norm2(x))
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, V, d, H, L, T):
        super().__init__()
        hidden = int(8 * d / 3)                       # SwiGLU 常用 8/3·d，使参数量≈4d 的普通 MLP
        hidden = 64 * ((hidden + 63) // 64)
        self.tok = nn.Embedding(V, d)                # V*d
        self.pos = nn.Embedding(T, d)                # T*d（可学习绝对位置；RoPE 见第 10 篇）
        self.blocks = nn.ModuleList(Block(d, H, hidden) for _ in range(L))
        self.norm_f = RMSNorm(d)
        self.head = nn.Linear(d, V, bias=False)      # d*V（这里不与 tok 共享权重）
        self.hidden = hidden
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):            # idx: [B, T]
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))   # [B, T, d]
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.norm_f(x))           # [B, T, V]
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, n_new, temperature=0.8):
        for _ in range(n_new):                       # 无 KV 缓存，每步重算全部（见第 04 篇）
            logits, _ = self(idx[:, -args.seq:])
            probs = (logits[:, -1, :] / temperature).softmax(-1)   # [B, V]
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx


# ---------------- 3. 手写注意力 vs PyTorch SDPA ----------------
q, k, v = (torch.randn(2, 4, 16, 32, device=device) for _ in range(3))
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
diff = (attention_by_hand(q, k, v) - ref).abs().max().item()
print(f"手写注意力 vs F.scaled_dot_product_attention: max|diff| = {diff:.2e}")

# ---------------- 4. 参数量：公式 vs 代码 ----------------
d, H, L, T = args.d_model, args.heads, args.layers, args.seq
model = GPT(V, d, H, L, T).to(device)
h = model.hidden
mlp_params = 8 * d * d if args.mlp == "gelu" else 3 * d * h
formula = V * d + T * d + L * (4 * d * d + mlp_params + 2 * d) + d + d * V
actual = sum(p.numel() for p in model.parameters())
print(f"d={d} heads={H} layers={L} hidden={h}  参数量 公式={formula:,}  代码={actual:,}")

# ---------------- 5. 训练循环（细节见第 03 篇） ----------------
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)


@torch.no_grad()
def estimate(iters=20):
    model.eval()
    out = {}
    for s in ("train", "val"):
        out[s] = sum(model(*get_batch(s))[1].item() for _ in range(iters)) / iters
    model.train()
    return out


t0 = time.time()
for step in range(args.steps + 1):
    lr = args.lr * min(1.0, (step + 1) / 100) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
    for g in opt.param_groups:
        g["lr"] = lr
    if step % 200 == 0 or step == args.steps:
        e = estimate()
        print(f"step {step:5d}  train {e['train']:.3f}  val {e['val']:.3f}  "
              f"lr {lr:.1e}  {time.time() - t0:6.1f}s")
    if step == args.steps:
        break
    x, y = get_batch("train")
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

print(f"训练用时 {time.time() - t0:.1f}s，初始理论 loss=ln(V)={math.log(V):.3f}")
torch.manual_seed(42)
start = torch.tensor([encode("ROMEO:\n")], device=device)
print("---- 采样 ----")
print(decode(model.generate(start, 400)[0].tolist()))
