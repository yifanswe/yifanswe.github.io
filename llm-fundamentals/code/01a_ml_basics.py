"""01a 机器学习从零开始：参数、损失与梯度下降
运行：python 01a_ml_basics.py   （Apple Silicon 上约 10–20 秒）
输出：终端数字 + llm-fundamentals/assets/01a-decision-boundary.png、01a-overfit.png
说明：本文件的模型都很小，CPU 比 mps 更快（mps 每次启动 kernel 有固定开销），
      所以默认用 cpu；把 DEVICE 改成 "mps" 结果在随机误差内一致。
"""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEVICE = "cpu"
ASSETS = Path(__file__).resolve().parent.parent / "assets"
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def section(t):
    print(f"\n===== {t} =====")


# ---------------------------------------------------------------------------
# 1. 线性回归，手写梯度下降（numpy）
# ---------------------------------------------------------------------------
section("1. 线性回归：手写梯度下降")
rng = np.random.default_rng(0)
N = 100
x = rng.uniform(-1, 1, size=N)                 # x: [N]   输入
y = 3.0 * x + 2.0 + 0.3 * rng.standard_normal(N)  # y: [N] 标签（真实规律 3x+2 加噪声）
print("前 3 个样本 (x, y):", [(round(float(a), 3), round(float(b), 3)) for a, b in zip(x[:3], y[:3])])

w, b = 0.0, 0.0                                # 参数：两个数
lr = 0.5
for step in range(201):
    pred = w * x + b                           # [N]
    err = pred - y                             # [N]
    loss = (err ** 2).mean()                   # 标量 MSE
    dw = 2 * (err * x).mean()                  # dL/dw
    db = 2 * err.mean()                        # dL/db
    if step < 3 or step in (10, 50, 200):
        print(f"step {step:3d}: w={w:.4f} b={b:.4f} loss={loss:.4f}  dw={dw:.4f} db={db:.4f}")
    w -= lr * dw
    b -= lr * db
# 闭式解（最小二乘）对照
A = np.stack([x, np.ones(N)], 1)               # [N, 2]
w_ls, b_ls = np.linalg.lstsq(A, y, rcond=None)[0]
print(f"最小二乘闭式解: w={w_ls:.4f} b={b_ls:.4f}")

# ---------------------------------------------------------------------------
# 2. 学习率：太小、合适、太大
# ---------------------------------------------------------------------------
section("2. 学习率扫描（全量梯度下降 50 步）")
for lr in [0.01, 0.1, 0.5, 0.9, 1.1]:
    w, b = 0.0, 0.0
    hist = []
    for step in range(50):
        err = w * x + b - y
        hist.append((err ** 2).mean())
        w -= lr * 2 * (err * x).mean()
        b -= lr * 2 * err.mean()
    print(f"lr={lr:<4}: loss@0={hist[0]:.3f} @5={hist[5]:.3f} @49={hist[49]:.4g}  w={w:.3f} b={b:.3f}")

# ---------------------------------------------------------------------------
# 3. mini-batch SGD 与 epoch
# ---------------------------------------------------------------------------
section("3. mini-batch SGD：batch=10，lr=0.1，每个 epoch 打乱一次")
w, b = 0.0, 0.0
bs, lr = 10, 0.1
for epoch in range(5):
    perm = rng.permutation(N)
    for i in range(0, N, bs):                  # 每 epoch N/bs = 10 步
        idx = perm[i:i + bs]                   # [bs]
        err = w * x[idx] + b - y[idx]
        w -= lr * 2 * (err * x[idx]).mean()
        b -= lr * 2 * err.mean()
    full = ((w * x + b - y) ** 2).mean()
    print(f"epoch {epoch}: 已走 {(epoch + 1) * N // bs} 步  w={w:.4f} b={b:.4f} 全量 loss={full:.4f}")

# ---------------------------------------------------------------------------
# 4. 分类：softmax + 交叉熵
# ---------------------------------------------------------------------------
section("4. softmax + 交叉熵")
z = torch.tensor([2.0, 1.0, 0.1])              # logits: [3]
p = torch.softmax(z, 0)
for target in range(3):
    print(f"标签={target}: p={p[target]:.4f}  -ln p={-math.log(p[target]):.4f}  "
          f"F.cross_entropy={F.cross_entropy(z[None], torch.tensor([target])).item():.4f}")
zz = z.clone().requires_grad_(True)
F.cross_entropy(zz[None], torch.tensor([0])).backward()
print("梯度 dL/dz（标签 0）:", [round(v, 4) for v in zz.grad.tolist()],
      " = p - onehot:", [round(v, 4) for v in (p - torch.tensor([1., 0, 0])).tolist()])
print(f"均匀猜 3 类的损失 ln(3) = {math.log(3):.4f}")

# ---------------------------------------------------------------------------
# 5. 为什么需要非线性：两个线性层 = 一个线性层
# ---------------------------------------------------------------------------
section("5. 两个线性层会坍缩成一个")
torch.manual_seed(0)
X = torch.randn(4, 2)                          # [4, 2]
W1, b1 = torch.randn(2, 8), torch.randn(8)     # [2, 8], [8]
W2, b2 = torch.randn(8, 3), torch.randn(3)     # [8, 3], [3]
two = (X @ W1 + b1) @ W2 + b2                  # [4, 3]
W, bb = W1 @ W2, b1 @ W2 + b2                  # [2, 3], [3]
one = X @ W + bb
print("两层线性 vs 合并后单层，最大差:", (two - one).abs().max().item())
relu_two = torch.relu(X @ W1 + b1) @ W2 + b2
print("中间加 ReLU 后与单层最大差:", round((relu_two - one).abs().max().item(), 4))


# ---------------------------------------------------------------------------
# 6. 两个半月数据集：线性模型 vs 2 层 MLP
# ---------------------------------------------------------------------------
def make_moons(n, noise, gen):
    """生成两个交错半月，返回 X: [n, 2] float, y: [n] long（0/1）"""
    n0 = n // 2
    t0 = torch.rand(n0, generator=gen) * math.pi
    t1 = torch.rand(n - n0, generator=gen) * math.pi
    a = torch.stack([torch.cos(t0), torch.sin(t0)], 1)
    b = torch.stack([1 - torch.cos(t1), 0.5 - torch.sin(t1)], 1)
    X = torch.cat([a, b]) + noise * torch.randn(n, 2, generator=gen)
    y = torch.cat([torch.zeros(n0), torch.ones(n - n0)]).long()
    return X, y


def mlp(hidden):
    return nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, 2))


def train(model, Xtr, ytr, Xva, yva, steps, lr, bs=64, wd=0.0, log_every=0, gen=None):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    hist = []
    for s in range(steps + 1):
        if s % 50 == 0 or s == steps:
            with torch.no_grad():
                tl = F.cross_entropy(model(Xtr), ytr).item()
                vl = F.cross_entropy(model(Xva), yva).item()
                ta = (model(Xtr).argmax(1) == ytr).float().mean().item()
                va = (model(Xva).argmax(1) == yva).float().mean().item()
            hist.append((s, tl, vl, ta, va))
            if log_every and s % log_every == 0:
                print(f"  step {s:4d}: train loss={tl:.4f} acc={ta:.3f} | val loss={vl:.4f} acc={va:.3f}")
        if s == steps:
            break
        idx = torch.randint(0, len(Xtr), (min(bs, len(Xtr)),), generator=gen)  # [bs]
        logits = model(Xtr[idx])               # [bs, 2]
        loss = F.cross_entropy(logits, ytr[idx])
        opt.zero_grad()
        loss.backward()                        # 每个参数的 .grad 被填好
        opt.step()                             # p -= lr * (带动量的) grad
    return hist


section("6. 两个半月：线性模型 vs 2 层 MLP")
g = torch.Generator().manual_seed(0)
torch.manual_seed(0)
X, yl = make_moons(1000, 0.15, g)
perm = torch.randperm(1000, generator=g)
Xtr, ytr = X[perm[:800]], yl[perm[:800]]       # [800, 2], [800]
Xva, yva = X[perm[800:]], yl[perm[800:]]       # [200, 2], [200]

lin = nn.Linear(2, 2)
print("线性模型（参数", sum(p.numel() for p in lin.parameters()), "个）:")
h_lin = train(lin, Xtr, ytr, Xva, yva, 1000, 0.1, log_every=500, gen=g)
net = mlp(32)
print("MLP 2→32→2（参数", sum(p.numel() for p in net.parameters()), "个）:")
h_mlp = train(net, Xtr, ytr, Xva, yva, 1000, 0.1, log_every=250, gen=g)
print("第一层权重 shape:", tuple(net[0].weight.shape), " 第二层:", tuple(net[2].weight.shape))

# 决策边界图
xx, yy = torch.meshgrid(torch.linspace(-1.6, 2.6, 300), torch.linspace(-1.1, 1.6, 200), indexing="xy")
grid = torch.stack([xx.flatten(), yy.flatten()], 1)  # [60000, 2]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, model, name, h in [(axes[0], lin, "线性模型 Linear(2,2)", h_lin), (axes[1], net, "MLP 2→32→ReLU→2", h_mlp)]:
    with torch.no_grad():
        pr = torch.softmax(model(grid), 1)[:, 1].reshape(xx.shape)
    ax.contourf(xx, yy, pr, levels=20, cmap="RdBu_r", alpha=0.6)
    ax.contour(xx, yy, pr, levels=[0.5], colors="k", linewidths=1.5)
    ax.scatter(Xva[:, 0], Xva[:, 1], c=yva, cmap="RdBu_r", s=12, edgecolors="k", linewidths=0.3)
    ax.set_title(f"{name}\n验证准确率 {h[-1][4]:.3f}")
fig.suptitle("黑线：p(类别1)=0.5 的决策边界；点：200 个验证样本")
fig.tight_layout()
fig.savefig(ASSETS / "01a-decision-boundary.png", dpi=110)
print("已保存", ASSETS / "01a-decision-boundary.png")

# ---------------------------------------------------------------------------
# 7. 过拟合：数据太少 + 模型太大；weight decay
# ---------------------------------------------------------------------------
section("7. 过拟合：40 个训练样本（噪声 0.35），MLP 2→512→512→2")
g2 = torch.Generator().manual_seed(1)
torch.manual_seed(1)
Xs, ys = make_moons(40, 0.35, g2)
Xv, yv = make_moons(1000, 0.35, g2)


def big():
    return nn.Sequential(nn.Linear(2, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 2))


torch.manual_seed(2)
m_big = big()
print("参数个数:", sum(p.numel() for p in m_big.parameters()))
h_big = train(m_big, Xs, ys, Xv, yv, 3000, 0.05, bs=40, log_every=500, gen=g2)
torch.manual_seed(2)
m_wd = big()
print("同一模型 + weight_decay=1e-2:")
h_wd = train(m_wd, Xs, ys, Xv, yv, 3000, 0.05, bs=40, wd=1e-2, log_every=1000, gen=g2)
torch.manual_seed(2)
m_small = mlp(8)
print("小模型 2→8→2（参数", sum(p.numel() for p in m_small.parameters()), "个）:")
h_small = train(m_small, Xs, ys, Xv, yv, 3000, 0.05, bs=40, log_every=1000, gen=g2)
best = min(h_big, key=lambda r: r[2])
print(f"大模型验证 loss 最低出现在 step {best[0]}: {best[2]:.4f}（最终 {h_big[-1][2]:.4f}）")

fig, ax = plt.subplots(figsize=(7, 4))
for h, name, c in [(h_big, "大模型", "C3"), (h_wd, "大模型+weight decay", "C2"), (h_small, "小模型 2→8→2", "C0")]:
    s = [r[0] for r in h]
    ax.plot(s, [r[1] for r in h], c, ls="--", label=f"{name} 训练")
    ax.plot(s, [r[2] for r in h], c, label=f"{name} 验证")
ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("交叉熵 loss（对数轴）")
ax.set_title("40 个训练样本：训练 loss 一路降，验证 loss 先降后升")
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(ASSETS / "01a-overfit.png", dpi=110)
print("已保存", ASSETS / "01a-overfit.png")

# ---------------------------------------------------------------------------
# 8. 嵌入：一张可学习的查找表
# ---------------------------------------------------------------------------
section("8. 嵌入 = 查表 = one-hot @ 矩阵")
torch.manual_seed(0)
V, d = 6, 4
emb = nn.Embedding(V, d)                       # weight: [V, d]
ids = torch.tensor([3, 1, 3])                  # [3]
look = emb(ids)                                # [3, d]
onehot = F.one_hot(ids, V).float()             # [3, V]
print("查表与 one-hot@W 最大差:", (look - onehot @ emb.weight).abs().max().item())
look.sum().backward()
print("每一行梯度是否非零:", (emb.weight.grad.abs().sum(1) > 0).tolist(), "  第 3 行梯度:", emb.weight.grad[3].tolist())

# ---------------------------------------------------------------------------
# 9. 下一个 token 预测 = 词表上的分类
# ---------------------------------------------------------------------------
section("9. 下一个字符预测：嵌入 + 线性层，在小文本上训练")
text = ("hello world. hello there. the world is wide. " * 20)
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])   # [L]
xs, ys_ = data[:-1], data[1:]                  # 输入是当前字符，标签是下一个字符
print(f"词表大小 V={V}，样本数 {len(xs)}，均匀猜测的损失 ln(V)={math.log(V):.4f}")
torch.manual_seed(0)
model = nn.Sequential(nn.Embedding(V, 16), nn.Linear(16, V))   # [B] -> [B,16] -> [B,V]
opt = torch.optim.Adam(model.parameters(), lr=0.05)
for step in range(301):
    logits = model(xs)                          # [L-1, V]
    loss = F.cross_entropy(logits, ys_)
    if step in (0, 50, 100, 300):
        print(f"  step {step:3d}: loss={loss.item():.4f}")
    opt.zero_grad(); loss.backward(); opt.step()
# 统计计数得到的最优 bigram 损失（只看前一个字符的模型能达到的下界）
cnt = torch.zeros(V, V)
for a, b_ in zip(xs.tolist(), ys_.tolist()):
    cnt[a, b_] += 1
P = cnt / cnt.sum(1, keepdim=True)
print(f"计数法 bigram 的最优损失: {-(P[xs, ys_].log()).mean().item():.4f}")
with torch.no_grad():
    pr = torch.softmax(model(torch.tensor([stoi["l"]])), 1)[0]
top = pr.topk(3)
print("'l' 之后的 top-3:", [(chars[i], round(v, 3)) for v, i in zip(top.values.tolist(), top.indices.tolist())])
