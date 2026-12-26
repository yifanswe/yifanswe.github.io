"""engine.py — 阶段 3/4 的小推理引擎：分页 KV（块大小 16）+ 连续批处理 + chunked prefill + 前缀缓存。
结构对照 vLLM V1：BlockPool/KVCacheManager（块分配、引用计数、块哈希）、Scheduler（token 预算）、
ModelRunner（forward_paged）。只做 greedy 采样、单进程、CPU。
"""
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import torch

BLOCK = 16


@dataclass
class Req:
    rid: int
    prompt: list
    max_new: int
    arrival: float = 0.0
    out: list = field(default_factory=list)
    table: list = field(default_factory=list)     # 块表：逻辑块 i -> 物理块号
    computed: int = 0                             # 已写入 KV 的 token 数
    cached_hit: int = 0                           # 前缀缓存命中的 token 数
    t_tokens: list = field(default_factory=list)  # 每个输出 token 的产生时刻
    hashes: list = field(default_factory=list)    # 已满块的链式哈希

    @property
    def seq(self):
        return self.prompt + self.out

    def done(self):
        return len(self.out) >= self.max_new


class BlockPool:
    """物理块池。free 是 LRU 有序字典：引用计数归零的块进队尾，分配从队首取；
    带哈希的空闲块仍留在 cached 里，被再次命中就\"复活\"（vLLM 的做法）。"""

    def __init__(self, n, prefix_cache):
        self.n, self.pc = n, prefix_cache
        self.ref = [0] * n
        self.free = OrderedDict((i, None) for i in range(n))
        self.cached = {}            # hash -> block
        self.hash_of = {}           # block -> hash

    def num_free(self):
        return len(self.free)

    def alloc(self):
        b, _ = self.free.popitem(last=False)
        if b in self.hash_of:                      # 淘汰：这个块的旧内容作废
            del self.cached[self.hash_of.pop(b)]
        self.ref[b] = 1
        return b

    def touch(self, b):                            # 命中缓存：引用 +1，若在空闲队列中则取出
        if self.ref[b] == 0:
            del self.free[b]
        self.ref[b] += 1

    def release(self, b):
        self.ref[b] -= 1
        if self.ref[b] == 0:
            self.free[b] = None

    def register(self, b, h):
        if self.pc and h not in self.cached:
            self.cached[h] = b
            self.hash_of[b] = h


class Engine:
    # 模拟时钟：每步耗时 = STEP_FIXED_MS + STEP_PER_TOKEN_MS × 本步 token 数（毫秒）。
    # 到达、TTFT、ITL、吞吐都按这个时钟算，结果与机器快慢、后台负载无关，每次运行完全相同。
    # 两个常数取自本机（M1 CPU）实测的量级：单 token decode 一步约 0.9 ms，128 token 的一步约 3 ms。
    STEP_FIXED_MS = 0.8
    STEP_PER_TOKEN_MS = 0.02

    def __init__(self, model, num_blocks=96, token_budget=128, max_seqs=16, prefix_cache=False, clock="sim"):
        c = model.c
        self.clock = clock                       # "sim"：模拟时钟（默认，可复现）；"wall"：真实墙钟
        self.now = 0.0                           # 模拟时钟当前时刻（秒）
        self.m, self.T = model, c.T
        self.pool = BlockPool(num_blocks, prefix_cache)
        # KV 池：[L, 2(K/V), num_blocks*BLOCK, H_kv, d_h]
        self.kv = torch.zeros(c.L, 2, num_blocks * BLOCK, c.H_kv, c.d_h)
        self.budget, self.max_seqs, self.pc = token_budget, max_seqs, prefix_cache
        self.waiting, self.running, self.finished = [], [], []
        self.stats = dict(steps=0, preempt=0, prefill_tok=0, decode_tok=0, util=[], naive_util=[],
                          prompt_tok=0, hit_tok=0, batch=[])

    # ---------- 前缀缓存：新请求进入时查表 ----------
    def _match_prefix(self, r):
        if not self.pc:
            return
        h, n_full = None, (len(r.prompt) - 1) // BLOCK   # 至少留 1 个 token 要算，才能产生 logits
        for i in range(n_full):
            h = hash((h, tuple(r.prompt[i * BLOCK:(i + 1) * BLOCK])))
            b = self.pool.cached.get(h)
            if b is None:
                break
            self.pool.touch(b)
            r.table.append(b)
            r.hashes.append(h)
            r.computed += BLOCK
        r.cached_hit = r.computed

    def _register_full_blocks(self, r):
        while len(r.hashes) < r.computed // BLOCK:
            i = len(r.hashes)
            h = hash((r.hashes[-1] if r.hashes else None, tuple(r.seq[i * BLOCK:(i + 1) * BLOCK])))
            r.hashes.append(h)
            self.pool.register(r.table[i], h)

    def _ensure_blocks(self, r, n_tokens):
        need = (n_tokens + BLOCK - 1) // BLOCK - len(r.table)
        if need > self.pool.num_free():
            return False
        r.table += [self.pool.alloc() for _ in range(need)]
        return True

    def _free(self, r):
        for b in reversed(r.table):                 # 逆序释放：尾部块先被淘汰，前缀块留得久
            self.pool.release(b)
        r.table, r.hashes, r.computed = [], [], 0

    # ---------- 调度：一步 ----------
    def schedule(self):
        budget, segs = self.budget, []
        # 1) 先给 running 里的请求（decode 或未完成的 prefill 块）
        i = 0
        while i < len(self.running) and budget > 0:
            r = self.running[i]
            n = min(len(r.seq) - r.computed, budget)
            while not self._ensure_blocks(r, r.computed + n):
                victim = self.running.pop()          # 抢占最后加入的请求（重算式）
                self._free(victim)
                self.waiting.insert(0, victim)
                self.stats["preempt"] += 1
                if victim is r:
                    n = 0
                    break
            if n == 0:
                break
            segs.append((r, n))
            budget -= n
            i += 1
        # 2) 再从 waiting 里接新请求（按到达顺序），用 chunked prefill 填满剩余预算
        now = self._now()
        while self.waiting and budget > 0 and len(self.running) < self.max_seqs:
            r = self.waiting[0]
            if r.arrival > now:
                break
            if r.computed == 0 and not r.table:
                self._match_prefix(r)
            n = min(len(r.seq) - r.computed, budget)
            if not self._ensure_blocks(r, r.computed + n):
                break
            self.waiting.pop(0)
            self.running.append(r)
            if r.cached_hit and not r.t_tokens:
                self.stats["hit_tok"] += r.cached_hit
            segs.append((r, n))
            budget -= n
        return segs

    @torch.no_grad()
    def step(self):
        segs = self.schedule()
        if not segs:
            return False
        batch = []
        for r, n in segs:
            slots = [r.table[p // BLOCK] * BLOCK + p % BLOCK for p in range(r.computed + n)]
            batch.append((r.seq[r.computed:r.computed + n], r.computed, slots))
        logits = self.m.forward_paged(batch, self.kv)          # [n_seg, V]
        if self.clock == "sim":
            self.now += (self.STEP_FIXED_MS + self.STEP_PER_TOKEN_MS * sum(n for _, n in segs)) / 1e3
        now = self._now()
        for (r, n), lg in zip(segs, logits):
            is_decode = r.computed == len(r.seq) - 1 and r.out
            self.stats["decode_tok" if is_decode else "prefill_tok"] += n
            r.computed += n
            self._register_full_blocks(r)
            if r.computed == len(r.seq):                       # 这一段算到了序列末尾 -> 采样
                r.out.append(int(lg.argmax()))
                r.t_tokens.append(now)
        # 记录块利用率：已写 KV 的 token / 已分配块容量；朴素连续分配按 max_len=T 预留
        live = [r for r in self.running]
        used = sum(r.computed for r in live)
        blocks = len({b for r in live for b in r.table})
        self.stats["util"].append(used / max(1, blocks * BLOCK))
        self.stats["naive_util"].append(used / max(1, len(live) * self.T))
        self.stats["batch"].append(len(segs))
        self.stats["steps"] += 1
        for r in [r for r in self.running if r.done()]:
            self.running.remove(r)
            self._free(r)
            self.finished.append(r)
        return True

    def _now(self):
        return self.now if self.clock == "sim" else time.perf_counter()

    def run(self, reqs):
        """返回总耗时（秒）：模拟时钟下是模拟时间，墙钟下是真实时间。"""
        t0 = self._now()
        for r in reqs:
            r.arrival += t0
            self.stats["prompt_tok"] += len(r.prompt)
        self.waiting = sorted(reqs, key=lambda r: r.arrival)
        while self.waiting or self.running:
            if not self.step():                                # 还没有请求到达
                if self.clock == "sim":
                    self.now = max(self.now, self.waiting[0].arrival)
                else:
                    time.sleep(0.0005)
        return self._now() - t0


def report(reqs, wall, st, label):
    import numpy as np
    ttft = np.array([r.t_tokens[0] - r.arrival for r in reqs]) * 1e3
    itl = np.concatenate([np.diff(r.t_tokens) for r in reqs]) * 1e3
    out_tok = sum(len(r.out) for r in reqs)
    print(f"[{label}] {len(reqs)} 请求  模拟耗时 {wall:.2f}s  输出吞吐 {out_tok / wall:.0f} tok/s  "
          f"steps={st['steps']}  平均每步段数 {np.mean(st['batch']):.1f}  抢占 {st['preempt']}")
    print(f"    TTFT p50 {np.percentile(ttft, 50):.0f} ms  p99 {np.percentile(ttft, 99):.0f} ms   "
          f"ITL p50 {np.percentile(itl, 50):.1f} ms  p99 {np.percentile(itl, 99):.1f} ms")
    return dict(tput=out_tok / wall, ttft50=np.percentile(ttft, 50), itl50=np.percentile(itl, 50))
