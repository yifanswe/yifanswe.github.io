"""03 练习 4：权重直接存 BF16 用 AdamW 训练 vs FP32（同一 (d) 任务，lr=1e-4，600 步）。用法：python solutions/03_ex4.py"""
import importlib.util, os, sys
_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "03_training.py")
_s = importlib.util.spec_from_file_location("t03", _p); t03 = importlib.util.module_from_spec(_s); _s.loader.exec_module(t03)
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(1)
D, H, C, N = 64, 256, 32, 4096
Xs = torch.randn(N, D)
teacher = nn.Sequential(nn.Linear(D, 128), nn.Tanh(), nn.Linear(128, C))
with torch.no_grad():
    Ys = teacher(Xs).argmax(1)
for dt in (torch.float32, torch.bfloat16):
    torch.manual_seed(2)
    m = nn.Sequential(nn.Linear(D, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU(), nn.Linear(H, C)).to(dt)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.1)   # 状态 m,v 也随参数是 BF16
    g = torch.Generator().manual_seed(3); row = []
    w0 = m[2].weight.detach().float().clone()
    for s in range(600):
        i = torch.randint(0, N, (128,), generator=g)
        loss = F.cross_entropy(m(Xs[i].to(dt)).float(), Ys[i])
        opt.zero_grad(); loss.backward(); opt.step()
        if s in (0, 100, 300, 599):
            with torch.no_grad():
                row.append(F.cross_entropy(m(Xs.to(dt)).float(), Ys).item())
    frac = (m[2].weight.detach().float() == w0).float().mean().item()
    print(f"{str(dt):15s} loss@0/100/300/599 = {[round(v, 3) for v in row]}   隐藏层权重 600 步后仍未变的比例 {frac:.1%}")
