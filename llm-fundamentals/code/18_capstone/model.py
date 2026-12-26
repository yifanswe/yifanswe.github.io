"""model.py — 第 02 篇的 GPT（RMSNorm + SwiGLU + pre-norm + 可学习绝对位置），改两处：
1. 注意力支持 GQA：H 个 query 头、H_kv 个 KV 头（H_kv=H 即 MHA）。
2. 三种前向：
   forward(idx)                         训练 / 无缓存生成：每次重算整段
   forward_cached(idx, cache, pos0)     连续 KV 缓存（第 04 篇写法）
   forward_paged(batch, pool)           分页 KV（第 07 篇）：K/V 写入块池，按块表读取
行向量约定 y = x W，nn.Linear 的权重存为 [out, in]，数学上等价于 W:[in, out]。
"""
import math
import os
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "tinyshakespeare.txt")


@dataclass
class Cfg:
    V: int = 65        # 词表
    D: int = 192       # 模型宽度
    H: int = 6         # query 头数
    H_kv: int = 6      # KV 头数
    L: int = 4         # 层数
    T: int = 256       # 最大序列长度（位置表大小）

    @property
    def d_h(self):
        return self.D // self.H


def load_text():
    text = open(DATA, encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    return text, (lambda s: [stoi[c] for c in s]), (lambda ids: "".join(itos[i] for i in ids))


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps, self.weight = eps, nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt() * self.weight


class Attn(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.H, self.Hkv, self.dh = c.H, c.H_kv, c.d_h
        self.wq = nn.Linear(c.D, c.H * c.d_h, bias=False)          # W_q: [D, H*d_h]
        self.wkv = nn.Linear(c.D, 2 * c.H_kv * c.d_h, bias=False)  # W_kv: [D, 2*H_kv*d_h]
        self.wo = nn.Linear(c.H * c.d_h, c.D, bias=False)

    def qkv(self, x):                                   # x: [B, t, D]
        B, t, _ = x.shape
        q = self.wq(x).view(B, t, self.H, self.dh)      # [B, t, H, d_h]
        k, v = self.wkv(x).view(B, t, 2, self.Hkv, self.dh).unbind(2)  # 各 [B, t, H_kv, d_h]
        return q, k, v

    def attend(self, q, k, v, mask):
        """q: [B,t,H,d_h]  k,v: [B,S,H_kv,d_h]  mask: [B 或 1, t, S]，True=可见 -> [B,t,D]"""
        B, t = q.shape[:2]
        g = self.H // self.Hkv
        q = q.transpose(1, 2)                                   # [B, H, t, d_h]
        k = k.transpose(1, 2).repeat_interleave(g, dim=1)       # [B, H, S, d_h]（GQA：组内共享）
        v = v.transpose(1, 2).repeat_interleave(g, dim=1)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)      # [B, H, t, S]
        s = s.masked_fill(~mask[:, None], float("-inf"))
        o = s.softmax(-1) @ v                                   # [B, H, t, d_h]
        return self.wo(o.transpose(1, 2).reshape(B, t, -1))


class SwiGLU(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.w_gate, self.w_up = nn.Linear(d, ff, bias=False), nn.Linear(d, ff, bias=False)
        self.w_down = nn.Linear(ff, d, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, c, ff):
        super().__init__()
        self.n1, self.attn, self.n2, self.mlp = RMSNorm(c.D), Attn(c), RMSNorm(c.D), SwiGLU(c.D, ff)


class GPT(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        ff = 64 * ((int(8 * c.D / 3) + 63) // 64)
        self.tok, self.pos = nn.Embedding(c.V, c.D), nn.Embedding(c.T, c.D)
        self.blocks = nn.ModuleList(Block(c, ff) for _ in range(c.L))
        self.norm_f, self.head = RMSNorm(c.D), nn.Linear(c.D, c.V, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    # ---------- 1. 无缓存：训练与朴素生成 ----------
    def forward(self, idx, targets=None):               # idx: [B, T]
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        mask = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()[None]
        for b in self.blocks:
            h = b.n1(x)
            q, k, v = b.attn.qkv(h)
            x = x + b.attn.attend(q, k, v, mask)
            x = x + b.mlp(b.n2(x))
        logits = self.head(self.norm_f(x))              # [B, T, V]
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    # ---------- 2. 连续 KV 缓存 ----------
    def forward_cached(self, idx, cache, pos0):
        """idx: [B, t] 新 token；cache: 每层 (k, v) 各 [B, S_past, H_kv, d_h] 或 None。"""
        B, t = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(pos0, pos0 + t, device=idx.device))
        S = pos0 + t
        qpos = torch.arange(pos0, S, device=idx.device)[:, None]
        mask = (torch.arange(S, device=idx.device)[None] <= qpos)[None]   # [1, t, S]
        new = []
        for i, b in enumerate(self.blocks):
            q, k, v = b.attn.qkv(b.n1(x))
            if cache is not None:
                k = torch.cat([cache[i][0], k], 1)
                v = torch.cat([cache[i][1], v], 1)
            new.append((k, v))
            x = x + b.attn.attend(q, k, v, mask)
            x = x + b.mlp(b.n2(x))
        return self.head(self.norm_f(x)), new

    # ---------- 3. 分页 KV ----------
    def forward_paged(self, segs, pool):
        """segs: list of (tokens[list], start_pos, slot_of_pos[list，长度 = start+len(tokens)])。
        每段是一个请求这一步要算的新 token（prefill 块或 1 个 decode token）。
        pool: [L, 2, num_slots, H_kv, d_h]，slot = block_id * BLOCK + offset。
        返回每段最后一个位置的 logits: [n_seg, V]。"""
        dev = pool.device
        B = len(segs)
        tq = max(len(s[0]) for s in segs)
        S = max(s[1] + len(s[0]) for s in segs)
        tok = torch.zeros(B, tq, dtype=torch.long)
        pos = torch.zeros(B, tq, dtype=torch.long)
        write = torch.zeros(B, tq, dtype=torch.long)       # 新 token 的写入 slot
        valid = torch.zeros(B, tq, dtype=torch.bool)
        read = torch.zeros(B, S, dtype=torch.long)         # 上下文每个位置的读取 slot
        mask = torch.zeros(B, tq, S, dtype=torch.bool)
        last = torch.zeros(B, dtype=torch.long)
        for i, (ts, p0, slots) in enumerate(segs):
            n = len(ts)
            tok[i, :n] = torch.tensor(ts)
            pos[i, :n] = torch.arange(p0, p0 + n)
            write[i, :n] = torch.tensor(slots[p0:p0 + n])
            valid[i, :n] = True
            read[i, :len(slots)] = torch.tensor(slots)
            mask[i, :n] = torch.arange(S)[None] <= torch.arange(p0, p0 + n)[:, None]
            mask[i, n:, 0] = True                          # 填充行随便看一个位置，避免全 -inf 出 NaN
            last[i] = n - 1
        x = self.tok(tok) + self.pos(pos)                  # [B, tq, D]
        wv = write[valid]
        for i, b in enumerate(self.blocks):
            q, k, v = b.attn.qkv(b.n1(x))
            pool[i, 0, wv] = k[valid]                      # 写入块池
            pool[i, 1, wv] = v[valid]
            K, Vv = pool[i, 0][read], pool[i, 1][read]     # 按块表收集：[B, S, H_kv, d_h]
            x = x + b.attn.attend(q, K, Vv, mask)
            x = x + b.mlp(b.n2(x))
        h = self.norm_f(x[torch.arange(B), last])          # [B, D]
        return self.head(h)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    m = GPT(Cfg(**ck["cfg"])).to(device)
    m.load_state_dict(ck["model"])
    return m.eval()


def save(m, path):
    torch.save({"cfg": asdict(m.c), "model": m.state_dict()}, path)
