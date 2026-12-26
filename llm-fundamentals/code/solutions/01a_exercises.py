"""01a 机器学习从零开始：练习 1–4 参考解答。运行：python 01a_exercises.py（CPU 约 1 分钟）
数据和超参数与 ../01a_ml_basics.py 相同，不写任何文件。"""
import math
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

# ---- 练习 1：学习率上限 ----
print("== 练习 1：学习率上限")
rng = np.random.default_rng(0)
N = 100
x = rng.uniform(-1, 1, size=N)
y = 3.0 * x + 2.0 + 0.3 * rng.standard_normal(N)
A = np.stack([x, np.ones(N)], 1)                 # [N, 2]
Hs = 2 / N * A.T @ A                             # [2, 2]，MSE 对 (w,b) 的二阶导数矩阵
lam = np.linalg.eigvalsh(Hs).max()
print(f"最大特征值 {lam:.4f}，上限 2/λ = {2/lam:.4f}")
for lr in (0.95, 1.0, 1.05):
    w = b = 0.0; hist = []
    for step in range(51):
        err = w * x + b - y
        hist.append((err ** 2).mean())
        w -= lr * 2 * (err * x).mean(); b -= lr * 2 * err.mean()
    print(f"lr={lr}: loss@49={hist[49]:.4g}  loss@50={hist[50]:.4g}")

# ---- 两个半月（与主脚本相同）----
def make_moons(n, noise, gen):
    n0 = n // 2
    t0 = torch.rand(n0, generator=gen) * math.pi
    t1 = torch.rand(n - n0, generator=gen) * math.pi
    a = torch.stack([torch.cos(t0), torch.sin(t0)], 1)
    b = torch.stack([1 - torch.cos(t1), 0.5 - torch.sin(t1)], 1)
    X = torch.cat([a, b]) + noise * torch.randn(n, 2, generator=gen)
    y = torch.cat([torch.zeros(n0), torch.ones(n - n0)]).long()
    return X, y

def train(model, Xtr, ytr, Xva, yva, steps, lr, bs=64, wd=0.0, gen=None):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    hist = []
    for s in range(steps + 1):
        if s % 50 == 0 or s == steps:
            with torch.no_grad():
                hist.append((s, F.cross_entropy(model(Xtr), ytr).item(), F.cross_entropy(model(Xva), yva).item(),
                             (model(Xva).argmax(1) == yva).float().mean().item()))
        if s == steps: break
        idx = torch.randint(0, len(Xtr), (min(bs, len(Xtr)),), generator=gen)
        loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    return hist

print("== 练习 2：去掉 ReLU")
g = torch.Generator().manual_seed(0); torch.manual_seed(0)
X, yl = make_moons(1000, 0.15, g)
perm = torch.randperm(1000, generator=g)
Xtr, ytr, Xva, yva = X[perm[:800]], yl[perm[:800]], X[perm[800:]], yl[perm[800:]]
_ = train(nn.Linear(2, 2), Xtr, ytr, Xva, yva, 1000, 0.1, gen=g)   # 与主脚本保持随机数序列一致
net = nn.Sequential(nn.Linear(2, 32), nn.Linear(32, 2))
h = train(net, Xtr, ytr, Xva, yva, 1000, 0.1, gen=g)
print(f"无 ReLU 的 2→32→2（{sum(p.numel() for p in net.parameters())} 参数）: val loss={h[-1][2]:.4f} acc={h[-1][3]:.3f}")

print("== 练习 3：训练样本 40 / 400 / 4000，大模型 2→512→512→2，3000 步")
def big():
    return nn.Sequential(nn.Linear(2, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 2))
for n in (40, 400, 4000):
    g2 = torch.Generator().manual_seed(1); torch.manual_seed(1)
    Xs, ys = make_moons(n, 0.35, g2)
    Xv, yv = make_moons(1000, 0.35, g2)
    torch.manual_seed(2)
    h = train(big(), Xs, ys, Xv, yv, 3000, 0.05, bs=40, gen=g2)
    best = min(h, key=lambda r: r[2]); last = h[-1]
    print(f"n={n:5d}: 最终 train={last[1]:.4f} val={last[2]:.4f} 差={last[2]-last[1]:.4f} val acc={last[3]:.3f} | "
          f"val 最低 step {best[0]}: {best[2]:.4f}，之后回升 {last[2]-best[2]:.4f}")

print("== 练习 4：tinyshakespeare 上的 bigram")
text = (Path(__file__).resolve().parent.parent / "data" / "tinyshakespeare.txt").read_text()
chars = sorted(set(text)); V = len(chars); stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text]); xs, ys_ = data[:-1], data[1:]
torch.manual_seed(0)
model = nn.Sequential(nn.Embedding(V, 16), nn.Linear(16, V))
opt = torch.optim.Adam(model.parameters(), lr=0.05)
for step in range(301):
    idx = torch.randint(0, len(xs), (8192,))
    loss = F.cross_entropy(model(xs[idx]), ys_[idx])
    if step == 0:
        with torch.no_grad(): print(f"V={V}  ln V={math.log(V):.4f}  初始全量 loss={F.cross_entropy(model(xs), ys_).item():.4f}")
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad(): print(f"训练 300 步后全量 loss={F.cross_entropy(model(xs), ys_).item():.4f}")
cnt = torch.zeros(V, V); cnt.index_put_((xs, ys_), torch.ones(len(xs)), accumulate=True)
P = cnt / cnt.sum(1, keepdim=True)
print(f"计数法 bigram 最优损失: {-(P[xs, ys_].log()).mean().item():.4f}")
