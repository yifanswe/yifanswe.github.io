"""04_kv_cache.py — 自回归生成：有/无 KV cache 对比 + 采样策略。
随机初始化的小 GPT（GQA），在 MPS（或 CPU）上运行，验证两种生成方式输出完全相同并测加速比。
运行：python 04_kv_cache.py
"""
import math, time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE = torch.float32  # 用 fp32 保证两条路径逐位可比


class Cfg:
    vocab = 4096
    d_model = 512
    n_layers = 8
    n_heads = 8        # query 头数
    n_kv_heads = 2     # GQA：KV 头数
    head_dim = 64
    max_seq = 1024


class Attn(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.c = c
        s.wq = nn.Linear(c.d_model, c.n_heads * c.head_dim, bias=False)
        s.wk = nn.Linear(c.d_model, c.n_kv_heads * c.head_dim, bias=False)
        s.wv = nn.Linear(c.d_model, c.n_kv_heads * c.head_dim, bias=False)
        s.wo = nn.Linear(c.n_heads * c.head_dim, c.d_model, bias=False)

    def forward(s, x, kv=None, pos0=0):
        # x: [B, T, d_model]；kv: (k_cache, v_cache) 每个 [B, kv_heads, S_past, head_dim] 或 None
        c, (B, T, _) = s.c, x.shape
        q = s.wq(x).view(B, T, c.n_heads, c.head_dim).transpose(1, 2)     # [B, H, T, hd]
        k = s.wk(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)  # [B, Hkv, T, hd]
        v = s.wv(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)  # [B, Hkv, T, hd]
        if kv is not None:                       # 把新 token 的 K/V 接到缓存后面
            k = torch.cat([kv[0], k], dim=2)     # [B, Hkv, S_past+T, hd]
            v = torch.cat([kv[1], v], dim=2)
        new_kv = (k, v)
        rep = c.n_heads // c.n_kv_heads          # GQA：每个 KV 头服务 rep 个 query 头
        kk = k.repeat_interleave(rep, dim=1)     # [B, H, S, hd]
        vv = v.repeat_interleave(rep, dim=1)
        S = kk.shape[2]
        att = (q @ kk.transpose(-1, -2)) / math.sqrt(c.head_dim)          # [B, H, T, S]
        # 因果掩码：第 i 个新 token 的绝对位置是 pos0+i，只能看 <= pos0+i 的位置
        qi = torch.arange(T, device=x.device)[:, None] + pos0
        kj = torch.arange(S, device=x.device)[None, :]
        att = att.masked_fill(kj > qi, float("-inf"))
        y = att.softmax(-1) @ vv                                           # [B, H, T, hd]
        return s.wo(y.transpose(1, 2).reshape(B, T, -1)), new_kv


class Block(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.n1, s.n2 = nn.RMSNorm(c.d_model), nn.RMSNorm(c.d_model)
        s.attn = Attn(c)
        s.mlp = nn.Sequential(nn.Linear(c.d_model, 4 * c.d_model, bias=False), nn.GELU(),
                              nn.Linear(4 * c.d_model, c.d_model, bias=False))

    def forward(s, x, kv=None, pos0=0):
        a, new_kv = s.attn(s.n1(x), kv, pos0)
        x = x + a
        return x + s.mlp(s.n2(x)), new_kv


class TinyGPT(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.c = c
        s.emb = nn.Embedding(c.vocab, c.d_model)
        s.pos = nn.Embedding(c.max_seq, c.d_model)   # 学习式绝对位置，简单起见
        s.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        s.norm = nn.RMSNorm(c.d_model)
        s.head = nn.Linear(c.d_model, c.vocab, bias=False)

    def forward(s, idx, cache=None, pos0=0):
        # idx: [B, T]；cache: 长度 n_layers 的 list，每项 (k, v)
        T = idx.shape[1]
        x = s.emb(idx) + s.pos(torch.arange(pos0, pos0 + T, device=idx.device))
        new_cache = []
        for i, b in enumerate(s.blocks):
            x, kv = b(x, None if cache is None else cache[i], pos0)
            new_cache.append(kv)
        return s.head(s.norm(x)), new_cache       # logits: [B, T, vocab]


@torch.no_grad()
def generate_no_cache(model, prompt, n_new):
    idx = prompt
    for _ in range(n_new):
        logits, _ = model(idx)                        # 每步把整段序列重算一遍：O(T) 个 token
        nxt = logits[:, -1].argmax(-1, keepdim=True)  # greedy: [B, 1]
        idx = torch.cat([idx, nxt], 1)
    return idx


@torch.no_grad()
def generate_kv_cache(model, prompt, n_new):
    logits, cache = model(prompt)                     # prefill：整段 prompt 并行算一次
    nxt = logits[:, -1].argmax(-1, keepdim=True)
    out = [prompt, nxt]
    pos = prompt.shape[1]
    for _ in range(n_new - 1):                        # decode：每步只喂 1 个新 token
        logits, cache = model(nxt, cache, pos0=pos)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        out.append(nxt)
        pos += 1
    return torch.cat(out, 1)


# ---------------- 采样 ----------------
def sample(logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, gen=None):
    """logits: [B, V] -> token ids [B, 1]。temperature=0 表示 greedy。"""
    if temperature == 0:
        return logits.argmax(-1, keepdim=True)
    logits = logits / temperature
    if top_k > 0:                                     # 只保留最大的 k 个
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = logits.softmax(-1)
    if min_p > 0:                                     # 丢掉 p < min_p * p_max 的 token
        pmax = probs.max(-1, keepdim=True).values
        probs = probs.masked_fill(probs < min_p * pmax, 0.0)
    if top_p < 1.0:                                   # nucleus：累计概率到 top_p 为止
        sp, si = probs.sort(-1, descending=True)
        csum = sp.cumsum(-1)
        sp = sp.masked_fill(csum - sp > top_p, 0.0)   # 保留使累计概率首次 >= top_p 的那个 token
        probs = torch.zeros_like(probs).scatter(-1, si, sp)
    probs = probs / probs.sum(-1, keepdim=True)
    return torch.multinomial(probs, 1, generator=gen)


def sync():
    if DEV == "mps":
        torch.mps.synchronize()


def timeit(fn, reps=3):
    fn(); sync()                                      # 预热
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t)
    return min(ts)


def main():
    c = Cfg()
    model = TinyGPT(c).to(DEV, DTYPE).eval()
    nparam = sum(p.numel() for p in model.parameters())
    print(f"device={DEV}  params={nparam/1e6:.1f}M  layers={c.n_layers} heads={c.n_heads} kv_heads={c.n_kv_heads} head_dim={c.head_dim}")
    bytes_per_tok = c.n_layers * 2 * c.n_kv_heads * c.head_dim * 4
    print(f"KV bytes/token (fp32) = {c.n_layers}*2*{c.n_kv_heads}*{c.head_dim}*4 = {bytes_per_tok} B")

    B, P, N = 1, 128, 256
    prompt = torch.randint(0, c.vocab, (B, P), device=DEV)
    a = generate_no_cache(model, prompt, N)
    b = generate_kv_cache(model, prompt, N)
    same = torch.equal(a, b)
    print(f"[正确性] prompt={P} new={N}: 两种生成 token 完全一致 = {same}; 不一致位置数 = {(a != b).sum().item()}")

    t0 = timeit(lambda: generate_no_cache(model, prompt, N))
    t1 = timeit(lambda: generate_kv_cache(model, prompt, N))
    print(f"[速度] no-cache {t0:.3f}s ({N/t0:.1f} tok/s)   kv-cache {t1:.3f}s ({N/t1:.1f} tok/s)   加速 {t0/t1:.2f}x")

    # prefill vs decode：同样处理 P 个 token，一次并行 vs 逐个
    def prefill():
        model(prompt)
    _, cache = model(prompt[:, :1])
    def decode_steps():
        cc, nxt = cache, prompt[:, :1]
        for i in range(1, P):
            _, cc = model(prompt[:, i:i+1], cc, pos0=i)
    with torch.no_grad():
        tp = timeit(prefill); td = timeit(decode_steps)
    print(f"[prefill vs decode] {P} 个 token：一次 prefill {tp*1e3:.1f} ms ({P/tp:.0f} tok/s)；逐个 decode {td*1e3:.1f} ms ({P/td:.0f} tok/s)")

    # 批大小对 decode 的影响：每步时间几乎不变 -> 吞吐近似线性上涨
    print("[batch] decode 64 步（prompt=128）：")
    for bs in (1, 4, 16, 64):
        pr = torch.randint(0, c.vocab, (bs, P), device=DEV)
        with torch.no_grad():
            _, cache_b = model(pr)
            def run():
                cc, nxt = cache_b, pr[:, -1:]
                for i in range(64):
                    lg, cc = model(nxt, cc, pos0=P + i)
                    nxt = lg[:, -1].argmax(-1, keepdim=True)
            t = timeit(run, reps=2)
        print(f"  batch={bs:3d}  每步 {t/64*1e3:6.2f} ms  吞吐 {bs*64/t:8.0f} tok/s")

    # 采样演示：在一个固定分布上看各策略保留多少候选
    g = torch.Generator().manual_seed(0)
    logits = torch.tensor([[4.0, 3.5, 3.0, 2.0, 1.0, 0.5, 0.0, -1.0]])
    print("[采样] logits =", logits.tolist()[0])
    print("  softmax       =", [round(x, 3) for x in logits.softmax(-1)[0].tolist()])
    for name, kw in [("greedy", dict(temperature=0)), ("T=0.5", dict(temperature=0.5)),
                     ("T=1.0", dict()), ("top_k=3", dict(top_k=3)),
                     ("top_p=0.9", dict(top_p=0.9)), ("min_p=0.1", dict(min_p=0.1))]:
        draws = torch.cat([sample(logits, gen=g, **kw) for _ in range(2000)], 0)[:, 0]
        hist = torch.bincount(draws, minlength=8).float() / 2000
        print(f"  {name:10s} 经验分布 = {[round(x, 3) for x in hist.tolist()]}")


if __name__ == "__main__":
    main()
