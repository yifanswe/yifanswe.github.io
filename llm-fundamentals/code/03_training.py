"""03_training.py — 训练基础的四个可运行实验（自包含，不依赖 02_gpt.py）

(a) 手写反向传播（线性层 + softmax 交叉熵）并与 autograd 对比
(b) 在 MPS/CPU 上实测一个小 GPT 的训练显存：权重 / 梯度 / 优化器状态 / 激活
(c) BF16 vs FP16 vs FP32 数值演示（精度、范围、累加误差）
(d) SGD / Adam / AdamW / Muon 在一个小任务上的损失曲线

运行：python 03_training.py      （Apple Silicon 约 1 分钟）
"""
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------------------------------------------------------- (a)
def part_a():
    print("=" * 70)
    print("(a) 手写反向传播 vs autograd")
    B, D, V = 4, 8, 10                     # batch, 输入维度, 词表大小
    x = torch.randn(B, D, dtype=torch.float64)              # x: [B, D]
    W = torch.randn(D, V, dtype=torch.float64) * 0.1        # W: [D, V]
    b = torch.zeros(V, dtype=torch.float64)                 # b: [V]
    y = torch.randint(0, V, (B,))                           # y: [B] 目标 token id

    # 前向
    z = x @ W + b                                           # logits z: [B, V]
    z_max = z.max(dim=1, keepdim=True).values
    logp = z - z_max - torch.log(torch.exp(z - z_max).sum(1, keepdim=True))  # [B, V]
    loss = -logp[torch.arange(B), y].mean()                 # 标量
    print(f"  初始 loss = {loss.item():.4f}   ln(V) = {math.log(V):.4f}")

    # 手写反向：dL/dz = (softmax(z) - onehot(y)) / B
    p = logp.exp()                                          # p: [B, V]
    dz = p.clone()
    dz[torch.arange(B), y] -= 1
    dz /= B                                                 # dz: [B, V]
    dW = x.T @ dz                                           # dW: [D, V]
    db = dz.sum(0)                                          # db: [V]
    dx = dz @ W.T                                           # dx: [B, D]

    # autograd
    xa, Wa, ba = (t.clone().requires_grad_() for t in (x, W, b))
    la = F.cross_entropy(xa @ Wa + ba, y)
    la.backward()
    for name, m, a in (("dW", dW, Wa.grad), ("db", db, ba.grad), ("dx", dx, xa.grad)):
        print(f"  {name}: shape={tuple(m.shape)}  max|手写-autograd| = {(m - a).abs().max().item():.2e}")

    # softmax 单独的反向：P = softmax(S)，已知 dP，求 dS = P ∘ (dP − rowsum(P ∘ dP))
    S = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64, requires_grad=True)   # S: [1, 3]
    dP = torch.tensor([[0.5, -1.0, 2.0]], dtype=torch.float64)                     # 上游梯度 dP: [1, 3]
    P = S.softmax(-1)
    P.backward(dP)
    Pd = P.detach()
    dS = Pd * (dP - (Pd * dP).sum(-1, keepdim=True))                                # [1, 3]
    print(f"  softmax 反向: P={[round(v, 4) for v in Pd[0].tolist()]}  rowsum(P∘dP)={(Pd*dP).sum().item():.4f}")
    print(f"    手写 dS={[round(v, 4) for v in dS[0].tolist()]}  autograd={[round(v, 4) for v in S.grad[0].tolist()]}"
          f"  max|diff|={(dS - S.grad).abs().max().item():.1e}")


# ---------------------------------------------------------------- 小 GPT（自包含）
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc1 = nn.Linear(d, 4 * d, bias=False)
        self.fc2 = nn.Linear(4 * d, d, bias=False)

    def forward(self, x):                                  # x: [B, T, d]
        B, T, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)   # 各 [B, T, d]
        q, k, v = (t.view(B, T, self.h, d // self.h).transpose(1, 2) for t in (q, k, v))  # [B, h, T, hd]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # [B, h, T, hd]
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, d))
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class TinyGPT(nn.Module):
    def __init__(self, V=4096, d=512, L=8, h=8, T=256):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.pos = nn.Embedding(T, d)
        self.blocks = nn.ModuleList(Block(d, h) for _ in range(L))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)

    def forward(self, idx, ckpt=False):                     # idx: [B, T]
        T = idx.shape[1]
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))  # [B, T, d]
        for blk in self.blocks:
            if ckpt:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.head(self.ln(x))                        # logits: [B, T, V]


# ---------------------------------------------------------------- (b)
def saved_activation_bytes(model, idx, ckpt):
    """统计 autograd 为反向保存的张量字节数（按 storage 去重）。"""
    seen, total = set(), 0

    def pack(t):
        nonlocal total
        key = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        if key not in seen:
            seen.add(key)
            total += t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        logits = model(idx, ckpt=ckpt)
        loss = F.cross_entropy(logits.flatten(0, 1), idx.flatten())
    return total, loss


def part_b():
    print("=" * 70)
    print(f"(b) 训练内存账本（设备 {DEV}）")
    MB = 2 ** 20
    model = TinyGPT().to(DEV)
    n = sum(p.numel() for p in model.parameters())
    w = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"  参数量 N = {n/1e6:.2f}M,  FP32 权重 = {w/MB:.1f} MiB")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    B, T = 8, 256
    idx = torch.randint(0, 4096, (B, T), device=DEV)

    act, loss = saved_activation_bytes(model, idx, ckpt=False)
    loss.backward()
    g = sum(p.grad.numel() * p.grad.element_size() for p in model.parameters())
    opt.step()
    s = sum(t.numel() * t.element_size() for st in opt.state.values() for t in st.values() if torch.is_tensor(t))
    print(f"  梯度 = {g/MB:.1f} MiB,  AdamW 状态(m,v) = {s/MB:.1f} MiB")
    print(f"  激活(B={B}, T={T}, 不重计算) = {act/MB:.1f} MiB")
    act_ck, _ = saved_activation_bytes(model, idx, ckpt=True)
    print(f"  激活(激活重计算)            = {act_ck/MB:.1f} MiB")
    for BB in (4, 16):
        a2, _ = saved_activation_bytes(model, torch.randint(0, 4096, (BB, T), device=DEV), ckpt=False)
        print(f"  激活(B={BB:2d}, T={T}) = {a2/MB:.1f} MiB")
    print(f"  合计(不重计算) = {(w+g+s+act)/MB:.1f} MiB = 16 字节/参数 x N + 激活")

    # 计时：重计算的代价
    if DEV == "mps":
        sync = torch.mps.synchronize
    else:
        sync = lambda: None
    for ck in (False, True):
        for i in range(6):
            if i == 2:
                sync(); t0 = time.time()
            loss = F.cross_entropy(model(idx, ckpt=ck).flatten(0, 1), idx.flatten())
            loss.backward()
        sync()
        print(f"  前向+反向 每步 {(time.time()-t0)/4*1000:.0f} ms  (checkpoint={ck})")


# ---------------------------------------------------------------- (c)
def part_c():
    print("=" * 70)
    print("(c) 浮点格式数值演示")
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        fi = torch.finfo(dt)
        print(f"  {str(dt):15s} max={fi.max:.3e}  最小正规数={fi.tiny:.3e}  eps={fi.eps:.3e}")
    for dt in (torch.float8_e4m3fn, torch.float8_e5m2):
        fi = torch.finfo(dt)
        print(f"  {str(dt):20s} max={fi.max:.1f}  最小正规数={fi.tiny:.3e}  eps={fi.eps}")

    x = torch.tensor([1.0 + 1 / 300, 70000.0, 1e-6, 3.14159265])
    print("  原值      :", [f"{v:.8g}" for v in x.tolist()])
    for dt in (torch.bfloat16, torch.float16, torch.float8_e4m3fn):
        print(f"  {str(dt)[6:]:13s}:", [f"{v:.8g}" for v in x.to(dt).float().tolist()])

    # 累加：在低精度累加器里一直 += 1e-3（模拟用 BF16 存权重做小步更新）
    n = 10000
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        acc = torch.tensor(1.0, dtype=dt)
        step = torch.tensor(1e-3, dtype=dt)
        for _ in range(n):
            acc = acc + step
        print(f"  1.0 + 10000 x 1e-3 在 {str(dt)[6:]:9s} 中累加 = {acc.item():.4f}  (真值 11.0)")

    # 梯度下溢：FP16 中很小的梯度变 0，loss scaling 把它救回来
    g = torch.tensor([1e-8, 1e-7, 3e-5])
    print("  小梯度 FP16 直接转换:", g.half().float().tolist())
    print("  乘 65536 后转 FP16 再除回:", (g * 65536).half().float().div(65536).tolist())
    # FP16 最小正规数 6.1e-5 以下还有次正规数（subnormal），精度逐渐变差，最小约 5.96e-8，再小就是 0
    sub = torch.tensor([6.1e-5, 1e-6, 1e-7, 5.96e-8, 2.9e-8])
    print("  FP16 次正规数区间:", [f"{v:.3g}->{w:.3g}" for v, w in zip(sub.tolist(), sub.half().float().tolist())])


# ---------------------------------------------------------------- (d)
def newton_schulz(G, steps=5):
    """Muon 的正交化：把 G 近似变成 U V^T（G = U S V^T），Keller Jordan 的系数。"""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + 1e-7)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tr else X


class Muon(torch.optim.Optimizer):
    """只用于二维权重矩阵的极简 Muon（含 Nesterov 动量与形状缩放）。"""
    def __init__(self, params, lr=0.02, momentum=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for gr in self.param_groups:
            for p in gr["params"]:
                st = self.state[p]
                buf = st.setdefault("m", torch.zeros_like(p))
                buf.mul_(gr["momentum"]).add_(p.grad)
                g = p.grad.add(buf, alpha=gr["momentum"])          # Nesterov
                u = newton_schulz(g)
                p.add_(u, alpha=-gr["lr"] * max(1, p.shape[0] / p.shape[1]) ** 0.5)


def part_d():
    print("=" * 70)
    print("(d) 优化器对比：3 层线性层（2 个隐藏层）的 MLP 学一个固定的随机'教师网络'的分类（CPU）")
    torch.manual_seed(1)
    D, H, C, N = 64, 256, 32, 4096
    Xs = torch.randn(N, D)                                    # [N, D]
    teacher = nn.Sequential(nn.Linear(D, 128), nn.Tanh(), nn.Linear(128, C))
    with torch.no_grad():
        Ys = teacher(Xs).argmax(1)                            # [N]
    print(f"  随机猜 loss = ln({C}) = {math.log(C):.3f}")

    def make():
        torch.manual_seed(2)
        return nn.Sequential(nn.Linear(D, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU(), nn.Linear(H, C))

    configs = {
        "SGD lr=0.1": lambda m: [torch.optim.SGD(m.parameters(), lr=0.1)],
        "SGD+mom lr=0.05": lambda m: [torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9)],
        "Adam lr=1e-3": lambda m: [torch.optim.Adam(m.parameters(), lr=1e-3)],
        "AdamW lr=1e-3 wd=0.1": lambda m: [torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)],
        # 按 Muon 作者建议：只把隐藏层矩阵交给 Muon；输入层、输出层和偏置仍用 AdamW
        "Muon(隐藏层)+AdamW": lambda m: [
            Muon([m[2].weight], lr=0.02),
            torch.optim.AdamW([p for n_, p in m.named_parameters() if n_ != "2.weight"], lr=1e-3)],
    }
    steps, bs = 600, 128
    marks = [0, 50, 100, 200, 400, 599]
    print("  " + f"{'优化器':24s}" + "".join(f"{'step'+str(s):>9s}" for s in marks))
    for name, mk in configs.items():
        m = make()
        opts = mk(m)
        g = torch.Generator().manual_seed(3)
        row = []
        for s in range(steps):
            i = torch.randint(0, N, (bs,), generator=g)
            loss = F.cross_entropy(m(Xs[i]), Ys[i])
            for o in opts:
                o.zero_grad()
            loss.backward()
            for o in opts:
                o.step()
            if s in marks:
                with torch.no_grad():
                    row.append(F.cross_entropy(m(Xs), Ys).item())
        print("  " + f"{name:24s}" + "".join(f"{v:9.3f}" for v in row))

    # Newton-Schulz 的效果：奇异值被推到 ~1
    G = torch.randn(256, 64) @ torch.diag(torch.logspace(-2, 1, 64))
    sv0 = torch.linalg.svdvals(G / G.norm())
    sv1 = torch.linalg.svdvals(newton_schulz(G))
    print(f"  NS 前奇异值范围 [{sv0.min():.4f}, {sv0.max():.4f}] -> NS 5 步后 [{sv1.min():.3f}, {sv1.max():.3f}]")


if __name__ == "__main__":
    t0 = time.time()
    # 用真实模型做静态内存与训练 FLOPs 估算（纯计算；参数量/token 数来自 DeepSeek-V4 报告 arXiv 2606.19348）
    def static_gb(N, opt_bytes):
        return 2 * N / 1e9, 2 * N / 1e9, 4 * N / 1e9, opt_bytes * N / 1e9
    for name, N in (("DeepSeek-V4-Flash(总参 284B)", 284e9), ("Llama-3.1-8B", 8.03e9)):
        w, g, m, o = static_gb(N, 8)
        print(f"{name}: BF16权重 {w:.0f} + BF16梯度 {g:.0f} + FP32主权重 {m:.0f} + Adam m,v {o:.0f} = {w+g+m+o:.0f} GB "
              f"(若全用 Muon 只存一份动量: {w+g+m+o/2:.0f} GB)")
    C = 6 * 13e9 * 32e12          # 激活参数 13B, 32T tokens
    print(f"DeepSeek-V4-Flash: C = 6 x 13e9 x 32e12 = {C:.2e} FLOPs; "
          f"按 H100 BF16 稠密峰值 989 TFLOPS、MFU 40% 折算 {C/(989e12*0.4)/3600:.2e} GPU 小时")
    part_a()
    part_b()
    part_c()
    part_d()
    print(f"总耗时 {time.time()-t0:.1f}s")
