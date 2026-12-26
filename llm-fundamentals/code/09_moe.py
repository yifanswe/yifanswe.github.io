"""09_moe.py —— 一个 top-k 混合专家（MoE）层 + 负载统计（CPU 即可，几秒跑完）。

1) 实现 DeepSeek-V3 风格的 MoE 前向：sigmoid 打分 -> top-k -> 选中分数归一化 -> 加权求和，外加 1 个共享专家；
2) 用"有偏"的随机数据制造负载不均，打印每个专家的 token 数直方图；
3) 两种均衡方法对比：
   a. Switch 风格辅助损失（auxiliary loss）：只用这个损失对路由器做梯度下降；
   b. DeepSeek-V3 无辅助损失（auxiliary-loss-free）偏置：每步按负载把 b_i 加/减 gamma，只影响选谁，不影响门控权重；
4) 容量因子（capacity factor）下的 token 丢弃率；
5) "按专家排序 + 分组矩阵乘"与逐 token 计算结果一致（grouped GEMM 的思路）。
"""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
D, FF, E, K, T = 64, 128, 16, 2, 4096   # 隐藏维度, 专家中间维度, 路由专家数, top-k, 每批 token 数


CENTERS = torch.randn(4, D)                                             # 4 个固定的簇中心: [4, D]


def make_tokens(T):
    """有偏数据：token 来自 4 个簇，第 0 簇占 70%，让路由天然偏向少数专家。x: [T, D]"""
    centers = CENTERS
    cid = torch.multinomial(torch.tensor([0.7, 0.1, 0.1, 0.1]), T, replacement=True)
    return centers[cid] + torch.randn(T, D)


class MoE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.centroid = torch.nn.Parameter(torch.randn(E, D) * 0.1)          # 路由器: e_i, [E, D]
        self.w1 = torch.nn.Parameter(torch.randn(E, D, FF) * D ** -0.5)       # 每个专家一个两层 MLP
        self.w2 = torch.nn.Parameter(torch.randn(E, FF, D) * FF ** -0.5)
        self.shared = torch.nn.Sequential(torch.nn.Linear(D, FF), torch.nn.SiLU(), torch.nn.Linear(FF, D))
        self.register_buffer("bias", torch.zeros(E))                          # 无辅助损失均衡用的 b_i

    def route(self, x, use_bias=True):
        s = torch.sigmoid(x @ self.centroid.T)                                # 亲和度 s: [T, E]
        sel = s + self.bias if use_bias else s                                 # b 只参与"选谁"
        idx = sel.topk(K, dim=-1).indices                                      # [T, K]
        g = s.gather(1, idx); g = g / g.sum(-1, keepdim=True)                  # 门控权重仍来自原始 s: [T, K]
        return s, idx, g

    def forward(self, x):
        s, idx, g = self.route(x)
        out = self.shared(x)                                                   # 共享专家：每个 token 都算
        # 分组计算：把 (token, slot) 按专家号排序，每个专家对自己那段做一次矩阵乘
        flat_e = idx.reshape(-1)                                              # [T*K]
        flat_t = torch.arange(x.shape[0]).repeat_interleave(K)                # [T*K] 对应的 token 号
        order = flat_e.argsort()
        counts = torch.bincount(flat_e, minlength=E)                           # 每个专家收到的 token 数: [E]
        xs = x[flat_t[order]]                                                  # dispatch 后的输入: [T*K, D]
        ys = torch.empty_like(xs)
        start = 0
        for e in range(E):                                                     # 真实系统里这是一个 grouped GEMM kernel
            n = counts[e].item()
            if n: ys[start:start + n] = F.silu(xs[start:start + n] @ self.w1[e]) @ self.w2[e]
            start += n
        y = torch.zeros_like(x)
        y.index_add_(0, flat_t[order], ys * g.reshape(-1)[order, None])        # combine：按门控加权回写
        return out + y, counts


def naive_forward(m, x):
    """逐 token 逐专家循环，作为正确性参考"""
    s, idx, g = m.route(x)
    y = m.shared(x).clone()
    for t in range(x.shape[0]):
        for j in range(K):
            e = idx[t, j]
            y[t] += g[t, j] * (F.silu(x[t] @ m.w1[e]) @ m.w2[e])
    return y


def hist(counts, title):
    c = counts.float(); ideal = T * K / E
    print(f"{title}: max/理想 = {c.max().item() / ideal:.2f}, 最少 = {int(c.min())}, 变异系数 CV = {(c.std() / c.mean()).item():.2f}")
    for e in range(E):
        print(f"  专家{e:2d} {int(c[e]):5d} " + "#" * int(40 * c[e] / c.max()))


def drop_rate(counts, cf):
    cap = int(cf * T * K / E)                                                   # 每个专家容量
    return (counts - cap).clamp(min=0).sum().item() / (T * K)


if __name__ == "__main__":
    x = make_tokens(T)
    m = MoE()
    with torch.no_grad():
        y, counts = m(x)
        ref = naive_forward(m, x[:256])
        y_small, _ = m(x[:256])
    print(f"[正确性] 分组计算 vs 逐 token 循环 最大误差 = {(y_small - ref).abs().max().item():.2e}")
    hist(counts, "\n[均衡前]")
    for cf in (1.0, 1.25, 2.0):
        print(f"  容量因子 {cf}: 丢弃 {drop_rate(counts, cf) * 100:.1f}% 的 (token, 专家) 分配")

    # ---- a. 辅助损失：只训练路由器 centroid ----
    ma = MoE(); ma.load_state_dict(m.state_dict())
    opt = torch.optim.SGD([ma.centroid], lr=5.0)
    for step in range(300):
        xb = make_tokens(T)
        s, idx, _ = ma.route(xb, use_bias=False)
        f = torch.bincount(idx.reshape(-1), minlength=E).float() / (T * K)     # 实际分到的比例（不可导）
        P = (s / s.sum(-1, keepdim=True)).mean(0)                              # 平均路由概率（可导）
        loss = E * (f * P).sum()                                               # Switch 式 aux loss，均匀时=1
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        _, ca = ma(x)
    hist(ca, "\n[辅助损失 300 步后]")
    print(f"  aux loss 最终 = {loss.item():.3f}（均匀分配时为 1.0）")

    # ---- b. 无辅助损失偏置（DeepSeek-V3） ----
    mb = MoE(); mb.load_state_dict(m.state_dict())
    gamma = 0.01
    with torch.no_grad():
        for step in range(300):
            xb = make_tokens(T)
            _, idx, _ = mb.route(xb)
            load = torch.bincount(idx.reshape(-1), minlength=E).float()
            mb.bias += gamma * torch.sign(load.mean() - load)                  # 过载减 gamma，欠载加 gamma
        _, cb = mb(x)
    hist(cb, "\n[无辅助损失偏置 300 步后]")
    print(f"  偏置范围 [{mb.bias.min().item():.2f}, {mb.bias.max().item():.2f}]，门控权重未被偏置改变")
    for cf in (1.0, 1.25):
        print(f"  容量因子 {cf}: 丢弃 {drop_rate(cb, cf) * 100:.1f}%")
