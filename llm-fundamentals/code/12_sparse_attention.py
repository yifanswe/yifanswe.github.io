"""12 稀疏注意力：Quest 页选择 vs MoBA 块均值选择，在埋了"针"的玩具注意力上比较。

运行：python 12_sparse_attention.py [--page 16] [--maxdot] [--adaptive]
输出：每个预算下的 注意力质量召回率 与 输出相对误差，以及 ./out/12_sparse_attention.png

玩具数据怎么造（尽量模仿真实 KV 的几个特征）：
  - 序列长 N=8192，head_dim d=128，页/块大小 P=16（Quest 与 MoBA 用同一个粒度，方便对比）。
  - 每一页有一个"主题向量"，页内 token 的 key = 主题向量 + 噪声（真实文本相邻 token 的 key 相关）。
  - 少数通道有固定的大偏移（真实模型 key 有 outlier channel）。
  - 第 0 个 token 是注意力汇（attention sink）：key 与所有 query 都有较大内积。
  - 埋 8 根"针"：单个 token 的 key 与 query 方向高度对齐，散落在不同页里，页内其余 15 个 token 是普通噪声。
只依赖 torch / numpy / matplotlib，Apple Silicon 上 CPU 几秒内跑完。
"""
import argparse
import math
import os
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(0)
dev = "cpu"  # 计算量很小，CPU 足够且结果可复现

ap = argparse.ArgumentParser()
ap.add_argument("--page", type=int, default=16, help="页/块大小 P（练习 1 改成 64）")
ap.add_argument("--maxdot", action="store_true", help="练习 2：加入 max(q·k_j) 理想块打分")
ap.add_argument("--adaptive", action="store_true", help="练习 3：打印覆盖 90%% 质量所需页数的分布")
args = ap.parse_args()

N, d, P = 8192, 128, args.page    # 序列长度、head_dim、页大小
n_pages = N // P                  # P=16 时 512 页
n_needles = 8
n_queries = 64                    # 每个 query 一套独立的数据，结果取平均


def make_case(seed, mode="token"):
    """mode="token"：针是单个 token（页里其余 15 个是噪声）；
    mode="block"：针是一整页 16 个 token 都和 q 中度对齐（模拟"一整段相关文字"）。"""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(d, generator=g)                     # q: [d]
    q = q / q.norm() * math.sqrt(d)                     # 让 q·k/sqrt(d) 的量级接近真实模型
    topic = torch.randn(n_pages, d, generator=g) * 1.0  # topic: [n_pages, d]
    K = topic.repeat_interleave(P, 0) + torch.randn(N, d, generator=g) * 0.3  # K: [N, d]
    outlier = torch.zeros(d); outlier[:4] = 3.0         # 4 个 outlier 通道
    K = K + outlier
    # 注意力汇：token 0 与 query 同向
    K[0] = q / q.norm() * 9.0 + outlier
    # 埋针：随机挑 8 个页，各放 1 个 token，和 q 高度对齐
    pages = torch.randperm(n_pages - 2, generator=g)[:n_needles] + 1
    offs = torch.randint(0, P, (n_needles,), generator=g)
    needle_pos = pages * P + offs
    if mode == "token":
        for p in needle_pos:
            K[p] = q / q.norm() * 10.0 + torch.randn(d, generator=g) * 0.3 + outlier
    else:
        for pg in pages:
            sl = slice(int(pg) * P, int(pg) * P + P)
            K[sl] = q / q.norm() * 6.0 + torch.randn(P, d, generator=g) * 0.3 + outlier
        needle_pos = pages * P
    V = torch.randn(N, d, generator=g)                  # V: [N, d]
    return q, K, V, needle_pos


def full_attention(q, K, V):
    s = K @ q / math.sqrt(d)            # s: [N] 每个历史 token 的打分
    p = torch.softmax(s, 0)             # p: [N] 注意力概率，和为 1
    return p, p @ V                     # o: [d]


def sparse_attention(q, K, V, keep_tokens):
    """只在被选中的 token 上做 softmax（重新归一化），这就是稀疏注意力实际算的东西。"""
    s = K[keep_tokens] @ q / math.sqrt(d)
    p = torch.softmax(s, 0)
    return p @ V[keep_tokens]


def quest_scores(q, K):
    """Quest：每页存逐通道 min/max（写时算好），读时用上界打分。"""
    Kp = K.view(n_pages, P, d)                 # [n_pages, P, d]
    kmin, kmax = Kp.min(1).values, Kp.max(1).values  # [n_pages, d] 各一份
    # 通道 i 上 q_i*k_i 的最大可能值 = max(q_i*min_i, q_i*max_i)，再按通道求和
    return torch.maximum(q * kmin, q * kmax).sum(-1)  # [n_pages]


def moba_scores(q, K):
    """MoBA：每块 key 的均值（mean pooling），与 q 做内积。"""
    kmean = K.view(n_pages, P, d).mean(1)      # [n_pages, d]
    return kmean @ q                           # [n_pages]


def select_pages(scores, budget_pages, must_keep):
    """top-k 选页；must_keep 里的页（当前页/最后一页）一定保留，占用预算。"""
    scores = scores.clone()
    scores[must_keep] = float("inf")
    return torch.topk(scores, budget_pages).indices


def pages_to_tokens(pages):
    return (pages[:, None] * P + torch.arange(P)[None]).reshape(-1)


budgets = [32, 64, 128, 256, 512, 1024, 2048]  # 以 token 计的预算
methods = ["Oracle（按真实页质量）", "Quest（min/max 上界）", "MoBA（块均值）"]
if args.maxdot:
    methods.append("MaxDot（页内 max q·k）")


def maxdot_scores(q, K):
    """理想块打分：每页取 max_j q·k_j。要读全部 key，只作上限参考。"""
    return (K.view(n_pages, P, d) @ q).max(1).values  # [n_pages]


def run(mode):
    mass = {m: np.zeros(len(budgets)) for m in methods}
    err = {m: np.zeros(len(budgets)) for m in methods}
    hit = {m: np.zeros(len(budgets)) for m in methods}
    need90 = []
    for qi in range(n_queries):
        q, K, V, needle_pos = make_case(qi, mode)
        p, o_full = full_attention(q, K, V)
        page_mass = p.view(n_pages, P).sum(1)               # [n_pages] 真实每页质量
        need90.append(int((torch.sort(page_mass, descending=True).values.cumsum(0) < 0.9).sum()) + 1)
        last_page = torch.tensor([n_pages - 1])             # decode 时"当前块"=最后一页
        sc = {methods[0]: page_mass, methods[1]: quest_scores(q, K), methods[2]: moba_scores(q, K)}
        if args.maxdot:
            sc[methods[3]] = maxdot_scores(q, K)
        needle_pages = set((needle_pos // P).tolist())
        for bi, B in enumerate(budgets):
            for m in methods:
                pages = select_pages(sc[m], B // P, last_page)
                toks = pages_to_tokens(pages)
                mass[m][bi] += p[toks].sum().item() / n_queries
                o = sparse_attention(q, K, V, toks)
                err[m][bi] += ((o - o_full).norm() / o_full.norm()).item() / n_queries
                hit[m][bi] += len(needle_pages & set(pages.tolist())) / n_needles / n_queries
    q, K, V, needle_pos = make_case(0, mode)
    p, _ = full_attention(q, K, V)
    ps = torch.sort(p, descending=True).values
    k95 = int((ps.cumsum(0) < 0.95).sum().item()) + 1
    print(f"\n[mode={mode}] N={N}, d={d}, page={P}; query 0: sink 质量={p[0]:.3f}, "
          f"针所在页质量={p.view(n_pages, P)[needle_pos // P].sum():.3f}, 覆盖 95% 质量需要 {k95} 个 token（{k95 / N:.2%}）")
    if args.adaptive:
        a = np.array(need90)
        print(f"覆盖 90% 质量所需页数（{n_queries} 个 query）：min={a.min()} 中位={int(np.median(a))} max={a.max()}")
    print(f"{'budget':>7} | " + " / ".join(m.split("（")[0] for m in methods))
    for bi, B in enumerate(budgets):
        row = " | ".join(f"mass={mass[m][bi]:.3f} err={err[m][bi]:.3f} hit={hit[m][bi]:.2f}" for m in methods)
        print(f"{B:>7} | {row}")
    return mass, err


results = {mode: run(mode) for mode in ["token", "block"]}

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
titles = {"token": "针=单个 token", "block": f"针=整页 {P} 个 token"}
for r, mode in enumerate(["token", "block"]):
    mass, err = results[mode]
    for m, c in zip(methods, ["k", "tab:blue", "tab:orange", "tab:green"]):
        ax[r, 0].plot(budgets, mass[m], "o-", color=c, label=m)
        ax[r, 1].plot(budgets, err[m], "o-", color=c, label=m)
    ax[r, 0].set_ylabel("选中 token 的注意力质量"); ax[r, 1].set_ylabel("输出相对误差"); ax[r, 1].set_yscale("log")
    ax[r, 0].set_title(titles[mode] + "：召回的注意力质量"); ax[r, 1].set_title(titles[mode] + "：输出误差")
for a in ax.flat:
    a.set_xscale("log", base=2); a.set_xlabel(f"预算（token 数，总长 {N}）"); a.grid(alpha=.3)
ax[0, 0].legend()
fig.tight_layout()
os.makedirs("out", exist_ok=True)
out = os.path.join("out", f"12_sparse_attention_P{P}.png" if P != 16 else "12_sparse_attention.png")
fig.savefig(out, dpi=110)
print("saved", out)
