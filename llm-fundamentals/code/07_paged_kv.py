"""07 Serving systems: a paged KV block allocator + scheduler simulator (pure Python, no GPU).

It is a *simulator*: no model runs. Each engine step costs time from a simple cost model
(STEP_FIXED_MS + PER_TOKEN_MS * tokens in the step), so absolute numbers are illustrative; the
*relative* behaviour of the policies (memory utilization, batch size, throughput) is the point.

Policies compared on the same synthetic request trace:
  static        : static batching, every request reserves max_model_len contiguous KV slots
  cont+reserve  : iteration-level (continuous) batching, still reserves max_model_len per request
  cont+paged    : continuous batching + paged KV blocks allocated on demand + chunked prefill
                  + recompute preemption (what vLLM V1 does)
  cont+paged+apc: the above + automatic prefix caching (hash of parent hash + block tokens, ref
                  counts, LRU free queue)
Also: copy-on-write demo for parallel sampling (n=4).

Run:  python 07_paged_kv.py
"""
import collections
import hashlib
import random
import statistics

BLOCK = 16                 # tokens per KV block (vLLM default block_size=16)
NUM_BLOCKS = 4096          # KV pool = 4096 * 16 = 65,536 token slots
MAX_MODEL_LEN = 2048       # max prompt + output tokens per request
TOKEN_BUDGET = 2048        # max tokens processed per engine step (max_num_batched_tokens)
MAX_SEQS = 256             # max running requests (max_num_seqs)
STEP_FIXED_MS = 8.0        # cost model: fixed cost per step (weights read once per step)
PER_TOKEN_MS = 0.02        # cost model: extra cost per token in the step


# ----------------------------------------------------------------------------- workload
def make_trace(n=600, seed=0, rate_per_s=40.0):
    rnd = random.Random(seed)
    system_prompts = [[rnd.randrange(50000) for _ in range(rnd.choice([256, 512, 768]))] for _ in range(4)]
    t, reqs = 0.0, []
    for i in range(n):
        t += rnd.expovariate(rate_per_s)
        user = [rnd.randrange(50000) for _ in range(int(min(1200, rnd.lognormvariate(5.0, 0.8))) + 1)]
        prompt = (rnd.choice(system_prompts) + user) if rnd.random() < 0.6 else user   # 60% share a system prompt
        out = int(min(MAX_MODEL_LEN - len(prompt), rnd.lognormvariate(5.0, 0.9) + 1))
        reqs.append(dict(id=i, arrival=t, prompt=prompt, out_len=max(1, out)))
    return reqs


# ----------------------------------------------------------------------------- block allocator
class BlockPool:
    """Physical KV blocks, ref counts, prefix-cache hash map, LRU free queue (like vLLM v1 KVCacheManager)."""

    def __init__(self, num_blocks, prefix_caching):
        self.ref = [0] * num_blocks
        self.hash_of = [None] * num_blocks
        self.free = collections.OrderedDict((b, None) for b in range(num_blocks))   # head = LRU
        self.cached = {}                    # block hash -> block id
        self.prefix_caching = prefix_caching

    def num_free(self):
        return len(self.free)

    def alloc(self):
        b, _ = self.free.popitem(last=False)        # pop LRU head
        if self.hash_of[b] is not None:             # evict its cached content
            self.cached.pop(self.hash_of[b], None)
            self.hash_of[b] = None
        self.ref[b] = 1
        return b

    def touch(self, b):                             # reuse a cached block
        if self.ref[b] == 0:
            self.free.pop(b)
        self.ref[b] += 1

    def release(self, blocks):
        for b in reversed(blocks):                  # tail blocks evicted first (vLLM frees in reverse)
            self.ref[b] -= 1
            if self.ref[b] == 0:
                if self.prefix_caching and self.hash_of[b] is not None:
                    self.free[b] = None             # keep content, append to LRU tail
                else:
                    self.hash_of[b] = None
                    self.free[b] = None

    def register(self, b, h):
        if self.prefix_caching and h not in self.cached:
            self.cached[h] = b
            self.hash_of[b] = h


def block_hashes(tokens):
    """hash(parent_hash, tokens in block) for every FULL block of the prompt."""
    hs, parent = [], b""
    for i in range(0, len(tokens) - len(tokens) % BLOCK, BLOCK):
        parent = hashlib.sha256(parent + str(tokens[i:i + BLOCK]).encode()).digest()
        hs.append(parent)
    return hs


# ----------------------------------------------------------------------------- simulator
class Req:
    def __init__(self, d):
        self.__dict__.update(d)
        self.total = len(self.prompt) + self.out_len
        self.reset()
        self.first_token_t = None
        self.preempted = 0

    def reset(self):
        self.computed = 0          # tokens whose KV is in the cache
        self.generated = 0
        self.blocks = []
        self.hashes_done = 0

    def tokens_so_far(self):       # prompt + generated tokens (all need KV eventually)
        return len(self.prompt) + self.generated


def simulate(reqs_in, policy):
    paged = policy.startswith("cont+paged")
    apc = policy.endswith("apc")
    reqs = [Req(r) for r in reqs_in]
    pending = collections.deque(reqs)               # not yet arrived
    waiting, running, done = collections.deque(), [], []
    pool = BlockPool(NUM_BLOCKS, apc)
    reserve_slots = NUM_BLOCKS * BLOCK // MAX_MODEL_LEN   # how many requests fit with max-len reservation
    t, steps, util_samples, batch_samples = 0.0, 0, [], []
    hit_tokens = prompt_tokens = preemptions = 0
    static_reserved = 0

    while pending or waiting or running:
        while pending and pending[0].arrival <= t:
            waiting.append(pending.popleft())
        if not waiting and not running:
            t = pending[0].arrival
            continue

        # ---------------- admission
        if policy == "static":
            if not running:                          # only start a new batch when the old one fully finished
                while waiting and len(running) < reserve_slots:
                    running.append(waiting.popleft())
                static_reserved = len(running)       # finished members keep their slots until the batch ends
        elif policy == "cont+reserve":
            while waiting and len(running) < reserve_slots:
                running.append(waiting.popleft())

        # ---------------- build this step's batch
        budget, sched = TOKEN_BUDGET, []             # sched: list of (req, num_new_tokens)
        if not paged:
            for r in running:
                n = (len(r.prompt) - r.computed) if r.computed < len(r.prompt) else 1
                n = min(n, budget)
                if n > 0:
                    sched.append((r, n))
                    budget -= n
        else:
            # decode / unfinished prefill of RUNNING requests first (vLLM V1 order)
            i = 0
            while i < len(running) and budget > 0:
                r = running[i]
                n = min(len(r.prompt) - r.computed, budget) if r.computed < len(r.prompt) else 1
                need = -(-(r.computed + n) // BLOCK) - len(r.blocks)
                while need > pool.num_free():         # out of blocks -> preempt the latest-admitted request
                    victim = running.pop()
                    pool.release(victim.blocks)
                    victim.reset()
                    victim.preempted += 1
                    preemptions += 1
                    waiting.appendleft(victim)        # recompute later, front of queue (FCFS)
                    if victim is r:
                        break
                if r not in running:
                    break
                for _ in range(need):
                    r.blocks.append(pool.alloc())
                sched.append((r, n))
                budget -= n
                i += 1
            # then admit WAITING requests while budget and blocks allow
            while waiting and budget > 0 and len(running) < MAX_SEQS:
                r = waiting[0]
                if apc and r.computed == 0 and not r.blocks:
                    hits = []
                    for h in block_hashes(r.prompt):
                        if h in pool.cached:
                            hits.append(pool.cached[h])
                        else:
                            break
                    hits = hits[: (len(r.prompt) - 1) // BLOCK]   # always compute >= 1 prompt token
                    for b in hits:
                        pool.touch(b)
                    r.blocks = list(hits)
                    r.computed = r.hashes_done = len(hits) * BLOCK
                    hit_tokens += r.computed
                    prompt_tokens += len(r.prompt)
                elif r.computed == 0 and not r.blocks:
                    prompt_tokens += len(r.prompt)
                n = min(len(r.prompt) - r.computed, budget)      # chunked prefill
                need = -(-(r.computed + n) // BLOCK) - len(r.blocks)
                if need > pool.num_free():
                    break
                for _ in range(need):
                    r.blocks.append(pool.alloc())
                waiting.popleft()
                running.append(r)
                sched.append((r, n))
                budget -= n

        if not sched:                                # nothing runnable (static batch waiting for arrivals)
            t = pending[0].arrival if pending else t + STEP_FIXED_MS / 1000
            continue

        # ---------------- "forward pass"
        ntok = sum(n for _, n in sched)
        t += (STEP_FIXED_MS + PER_TOKEN_MS * ntok) / 1000
        steps += 1
        batch_samples.append(len(sched))
        # KV utilization = slots holding real tokens / slots reserved or allocated for KV
        if paged:
            fill = {}                                # physical block -> filled slots (shared blocks counted once)
            for r in running:
                for bi, b in enumerate(r.blocks):
                    fill[b] = max(fill.get(b, 0), min(BLOCK, r.computed - bi * BLOCK))
            used_blocks = NUM_BLOCKS - pool.num_free()
            util_samples.append((sum(max(0, f) for f in fill.values()), used_blocks * BLOCK))
        else:
            live = sum(r.computed for r in running)
            reserved = static_reserved if policy == "static" else len(running)
            util_samples.append((live, reserved * MAX_MODEL_LEN))

        # ---------------- postprocess
        for r, n in sched:
            r.computed += n
            if apc:                                  # register newly full prompt blocks in the cache
                full = min(r.computed, len(r.prompt)) // BLOCK
                hs = block_hashes(r.prompt[: full * BLOCK])
                for bi in range(r.hashes_done // BLOCK, full):
                    pool.register(r.blocks[bi], hs[bi])
                r.hashes_done = full * BLOCK
            if r.computed >= len(r.prompt):          # prefill finished in this step -> one token sampled
                r.generated += 1
                if r.first_token_t is None:
                    r.first_token_t = t
        finished = [r for r in running if r.generated >= r.out_len]
        for r in finished:
            r.finish_t = t
            running.remove(r)
            done.append(r)
            if paged:
                pool.release(r.blocks)
        if policy == "static" and running and all(r.generated >= r.out_len for r in running):
            running.clear()

    out_tokens = sum(r.out_len for r in done)
    live = sum(a for a, _ in util_samples)
    cap = sum(b for _, b in util_samples)
    return dict(
        policy=policy, sim_seconds=t, out_tok_per_s=out_tokens / t, steps=steps,
        mean_batch=statistics.mean(batch_samples), kv_util=live / cap if cap else 0,
        ttft_p50=statistics.median(r.first_token_t - r.arrival for r in done),
        lat_p50=statistics.median(r.finish_t - r.arrival for r in done),
        preemptions=preemptions,
        prefix_hit=(hit_tokens / prompt_tokens) if prompt_tokens else 0.0,
    )


# ----------------------------------------------------------------------------- copy-on-write demo
def cow_demo(prompt_len=1000, n=4, out_len=200):
    pool = BlockPool(4096, prefix_caching=False)
    prompt_blocks = [pool.alloc() for _ in range(-(-prompt_len // BLOCK))]
    tables = []
    for _ in range(n):                               # n samples share every prompt block (ref count = n)
        for b in prompt_blocks:
            pool.touch(b)
        tables.append(list(prompt_blocks))
    pool.release(prompt_blocks)                      # drop the prefill's own reference
    copies = 0
    last_shared = prompt_len % BLOCK != 0            # last prompt block is partially filled -> will be written
    for tab in tables:
        lb = tab[-1]
        if last_shared and pool.ref[lb] > 1:         # copy-on-write before the first write
            nb = pool.alloc()
            pool.ref[lb] -= 1
            tab[-1] = nb
            copies += 1
        free_in_last = (-prompt_len) % BLOCK
        for _ in range(-(-max(0, out_len - free_in_last) // BLOCK)):
            tab.append(pool.alloc())
    used = 4096 - pool.num_free()
    no_share = n * (-(-(prompt_len + out_len) // BLOCK))
    print(f"\n== copy-on-write, parallel sampling n={n}, prompt={prompt_len}, output={out_len} tokens each")
    print(f"  blocks with sharing + CoW: {used}  (CoW copies: {copies})")
    print(f"  blocks without sharing   : {no_share}  -> saved {1 - used / no_share:.1%}")


if __name__ == "__main__":
    trace = make_trace()
    pl = [len(r["prompt"]) for r in trace]
    ol = [r["out_len"] for r in trace]
    print(f"trace: {len(trace)} requests over {trace[-1]['arrival']:.1f}s, prompt mean {statistics.mean(pl):.0f} "
          f"(max {max(pl)}), output mean {statistics.mean(ol):.0f} (max {max(ol)}) tokens")
    print(f"KV pool: {NUM_BLOCKS} blocks x {BLOCK} = {NUM_BLOCKS*BLOCK} token slots; "
          f"max-len reservation fits {NUM_BLOCKS*BLOCK//MAX_MODEL_LEN} requests\n")
    hdr = f"{'policy':15s} {'out tok/s':>9s} {'mean batch':>10s} {'KV util':>8s} {'TTFT p50 s':>10s} {'latency p50 s':>13s} {'preempt':>7s} {'prefix hit':>10s}"
    print(hdr)
    for pol in ("static", "cont+reserve", "cont+paged", "cont+paged+apc"):
        m = simulate(trace, pol)
        print(f"{m['policy']:15s} {m['out_tok_per_s']:9.0f} {m['mean_batch']:10.1f} {m['kv_util']:8.1%} "
              f"{m['ttft_p50']:10.2f} {m['lat_p50']:13.2f} {m['preemptions']:7d} {m['prefix_hit']:10.1%}")
    cow_demo()
