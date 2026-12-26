"""06 FlashAttention: tiled attention with online softmax, in pure numpy / PyTorch.

What this file does (all on a Mac, no NVIDIA GPU needed):
  1. online softmax on a tiny vector, printing m / l after every block (matches the article's worked example)
  2. tiled attention forward (FlashAttention-2 loop order: outer loop over Q blocks, inner over K/V blocks)
     -> compare with naive attention, report max abs error (float32 and float64)
  3. causal masking with block skipping
  4. backward pass by recomputation (only O and logsumexp L are saved), compared with torch autograd
  5. FlashAttention-4 style "conditional rescaling" (skip rescale unless max grows by > tau), count rescales
  6. Flash-Decoding (split-K): one query, KV split into chunks, combine with logsumexp
  7. peak memory (tracemalloc, numpy float32) and time: naive vs tiled for growing seq length

Run:  python 06_flash_attention.py
"""
import math
import time
import tracemalloc

import numpy as np
import torch

torch.manual_seed(0)
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- 1. online softmax on a vector
def online_softmax_demo():
    x = np.array([1.0, 3.0, 2.0, 5.0, 4.0, 0.0])   # x: [6], split into blocks of 2
    print("== 1. online softmax, x =", x.tolist(), "block=2")
    m, l = -np.inf, 0.0
    for j in range(0, len(x), 2):
        blk = x[j:j + 2]
        m_new = max(m, blk.max())
        l = l * math.exp(m - m_new) + np.exp(blk - m_new).sum()   # rescale old sum, add new block
        m = m_new
        print(f"  after block {blk.tolist()}: m={m:.0f}  l={l:.6f}")
    ref = np.exp(x - x.max()).sum()
    print(f"  final l={l:.6f}  reference sum(exp(x-max))={ref:.6f}")
    print("  softmax =", np.round(np.exp(x - m) / l, 4).tolist())


# ---------------------------------------------------------------- 2. naive vs tiled forward
def naive_attention(q, k, v, causal=False):
    # q, k, v: [N, d]  -> S, P: [N, N] fully materialized
    d = q.shape[-1]
    s = q @ k.T / math.sqrt(d)                       # S: [N, N]
    if causal:
        n = s.shape[0]
        s = np.where(np.tril(np.ones((n, n), dtype=bool)), s, -np.inf)
    s = s - s.max(axis=-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(axis=-1, keepdims=True)               # P: [N, N]
    return p @ v                                     # O: [N, d]


def flash_attention_fwd(q, k, v, br=64, bc=64, causal=False):
    """Tiled attention. Never builds an [N, N] matrix; largest temp is [br, bc].
    Returns O: [N, d] and L = m + log(l): [N] (the only statistic saved for backward)."""
    n, d = q.shape
    scale = 1.0 / math.sqrt(d)
    o = np.empty_like(q)
    lse = np.empty(n, dtype=q.dtype)
    for i in range(0, n, br):                        # outer loop: one Q block (one GPU thread block in FA2)
        qi = q[i:i + br]                             # qi: [br, d]
        m = np.full(qi.shape[0], -np.inf, dtype=q.dtype)   # running max   m: [br]
        l = np.zeros(qi.shape[0], dtype=q.dtype)           # running sum   l: [br]
        acc = np.zeros_like(qi)                            # un-normalized output acc: [br, d]
        j_end = min(n, i + br) if causal else n      # causal: blocks fully right of the diagonal are skipped
        for j in range(0, j_end, bc):                # inner loop: sweep K/V blocks
            s = qi @ k[j:j + bc].T * scale           # s: [br, bc]
            if causal and j + bc > i:                # only diagonal blocks need a mask
                rows = np.arange(i, i + qi.shape[0])[:, None]
                cols = np.arange(j, j + s.shape[1])[None, :]
                s = np.where(cols <= rows, s, -np.inf)
            m_new = np.maximum(m, s.max(axis=1))     # m_new: [br]
            p = np.exp(s - m_new[:, None])           # p: [br, bc]
            alpha = np.exp(m - m_new)                # correction for everything accumulated so far
            l = alpha * l + p.sum(axis=1)
            acc = alpha[:, None] * acc + p @ v[j:j + bc]   # acc: [br, d]
            m = m_new
        o[i:i + br] = acc / l[:, None]               # divide once at the end (FA2 trick)
        lse[i:i + br] = m + np.log(l)
    return o, lse


def check_forward():
    print("\n== 2/3. tiled forward vs naive (max abs error)")
    for dtype in (np.float32, np.float64):
        for causal in (False, True):
            n, d = 1000, 64                          # 1000 is not a multiple of 64: tests ragged last block
            q, k, v = (rng.standard_normal((n, d)).astype(dtype) for _ in range(3))
            ref = naive_attention(q, k, v, causal)
            out, _ = flash_attention_fwd(q, k, v, 64, 64, causal)
            print(f"  {np.dtype(dtype).name:8s} causal={causal!s:5s} N={n} d={d}: "
                  f"max|O_tiled - O_naive| = {np.abs(out - ref).max():.3e}")


# ---------------------------------------------------------------- 4. backward by recomputation
def flash_attention_bwd(q, k, v, o, lse, do, br=64, bc=64):
    """Uses only O, L=logsumexp, dO. Recomputes P block by block. All [N, d] or [N]."""
    n, d = q.shape
    scale = 1.0 / math.sqrt(d)
    dq, dk, dv = np.zeros_like(q), np.zeros_like(k), np.zeros_like(v)
    delta = (do * o).sum(axis=1)                     # D_i = rowsum(dO * O): [N]
    for j in range(0, n, bc):                        # FA2 backward: outer loop over K/V blocks
        kj, vj = k[j:j + bc], v[j:j + bc]
        for i in range(0, n, br):
            s = q[i:i + br] @ kj.T * scale           # recompute S block: [br, bc]
            p = np.exp(s - lse[i:i + br, None])      # recompute P block from saved L: [br, bc]
            dv[j:j + bc] += p.T @ do[i:i + br]       # dV_j += P^T dO_i
            dp = do[i:i + br] @ vj.T                 # dP: [br, bc]
            ds = p * (dp - delta[i:i + br, None])    # softmax backward
            dq[i:i + br] += ds @ kj * scale
            dk[j:j + bc] += ds.T @ q[i:i + br] * scale
    return dq, dk, dv


def check_backward():
    print("\n== 4. backward by recomputation vs torch autograd (float64)")
    n, d = 512, 64
    q, k, v, do = (rng.standard_normal((n, d)) for _ in range(4))
    o, lse = flash_attention_fwd(q, k, v)
    dq, dk, dv = flash_attention_bwd(q, k, v, o, lse, do)
    tq, tk, tv = (torch.tensor(x, requires_grad=True) for x in (q, k, v))
    to = torch.softmax(tq @ tk.T / math.sqrt(d), dim=-1) @ tv
    to.backward(torch.tensor(do))
    for name, a, b in (("dQ", dq, tq.grad), ("dK", dk, tk.grad), ("dV", dv, tv.grad)):
        print(f"  max|{name}_ours - {name}_torch| = {np.abs(a - b.numpy()).max():.3e}")
    print(f"  saved for backward: O {o.nbytes/1e3:.0f} KB + L {lse.nbytes/1e3:.1f} KB; "
          f"a materialized P would be {n*n*8/1e3:.0f} KB")


# ---------------------------------------------------------------- 5. FA4-style conditional rescaling
def conditional_rescale_count(n=4096, d=64, bc=64, tau=8.0):
    """Process one query row; only update the reference max when it grows by > tau (log2 domain,
    tau=8 means a factor of 256). Count how many times the accumulator is rescaled."""
    q = rng.standard_normal(d)
    k = rng.standard_normal((n, d))
    v = rng.standard_normal((n, d))
    s = (k @ q) / math.sqrt(d) * math.log2(math.e)   # log2-domain scores, like exp2 kernels: [n]
    exact = (np.exp2(s - s.max()) @ v) / np.exp2(s - s.max()).sum()
    res = {}
    for mode in ("always", "conditional"):
        m, l, acc, rescales = -np.inf, 0.0, np.zeros(d), 0
        for j in range(0, n, bc):
            blk = s[j:j + bc]
            m_blk = blk.max()
            if mode == "always" or m_blk - m > tau:
                m_new = max(m, m_blk)
                if m != -np.inf and m_new != m:
                    rescales += 1
                a = np.exp2(m - m_new) if m != -np.inf else 0.0
                l, acc, m = a * l, a * acc, m_new
            p = np.exp2(blk - m)                     # may exceed 1 (up to 2^tau) when the rescale is skipped
            l += p.sum()
            acc += p @ v[j:j + bc]
        res[mode] = (rescales, np.abs(acc / l - exact).max())
    print(f"\n== 5. FA4-style conditional rescaling, one row, N={n}, block={bc}, tau={tau}")
    for mode, (r, err) in res.items():
        print(f"  {mode:11s}: rescales={r:3d}/{n//bc} blocks, max abs error={err:.2e}")


# ---------------------------------------------------------------- 6. Flash-Decoding (split-K)
def flash_decoding(q, k, v, n_splits=8):
    """Decode step: q: [d] (one new token), k/v: [N, d] cache. Each split could run on a different SM."""
    d = q.shape[0]
    partial_o, partial_lse = [], []
    for kc, vc in zip(np.array_split(k, n_splits), np.array_split(v, n_splits)):
        s = kc @ q / math.sqrt(d)                    # s: [N/splits]
        m = s.max()
        p = np.exp(s - m)
        partial_o.append(p @ vc / p.sum())           # normalized within the split: [d]
        partial_lse.append(m + math.log(p.sum()))    # one scalar per split
    lse = np.array(partial_lse)                      # [splits]
    w = np.exp(lse - lse.max())
    w /= w.sum()                                     # weight of each split = its share of the softmax mass
    return (w[:, None] * np.array(partial_o)).sum(axis=0)


def check_flash_decoding():
    n, d = 32768, 128
    q = rng.standard_normal(d)
    k, v = rng.standard_normal((n, d)), rng.standard_normal((n, d))
    ref = naive_attention(q[None], k, v)[0]
    out = flash_decoding(q, k, v, n_splits=16)
    print(f"\n== 6. Flash-Decoding, N={n}, 16 splits: max abs error = {np.abs(out - ref).max():.2e}")


# ---------------------------------------------------------------- 7. peak memory and time
def peak_bytes(fn):
    tracemalloc.start()
    tracemalloc.reset_peak()
    t0 = time.perf_counter()
    fn()
    dt = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak, dt


def memory_benchmark():
    print("\n== 7. peak extra memory (tracemalloc, numpy float32, d=64, inputs excluded)")
    print(f"  {'N':>6} | {'naive MB':>9} | {'tiled MB':>9} | {'N*N*4 B (one S)':>15} | {'naive s':>7} | {'tiled s':>7}")
    d = 64
    for n in (1024, 2048, 4096, 8192):
        q, k, v = (rng.standard_normal((n, d)).astype(np.float32) for _ in range(3))
        pn, tn = peak_bytes(lambda: naive_attention(q, k, v))
        pt, tt = peak_bytes(lambda: flash_attention_fwd(q, k, v, 128, 128))
        print(f"  {n:6d} | {pn/2**20:9.1f} | {pt/2**20:9.2f} | {n*n*4/2**20:13.1f}MB | {tn:7.3f} | {tt:7.3f}")


def torch_device_check():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    n, h, d = 2048, 8, 64
    q, k, v = (torch.randn(1, h, n, d, device=dev) for _ in range(3))   # [batch, heads, seq, head_dim]
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    ours = np.stack([flash_attention_fwd(q[0, i].cpu().numpy(), k[0, i].cpu().numpy(),
                                         v[0, i].cpu().numpy())[0] for i in range(h)])
    err = np.abs(ours - ref[0].cpu().numpy()).max()
    print(f"\n== extra. vs torch scaled_dot_product_attention on {dev}, [1,{h},{n},{d}]: max abs error = {err:.2e}")


if __name__ == "__main__":
    online_softmax_demo()
    check_forward()
    check_backward()
    conditional_rescale_count()
    check_flash_decoding()
    memory_benchmark()
    torch_device_check()
