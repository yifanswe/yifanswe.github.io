"""15 策略梯度最小例子：∇E[r] = E[r ∇log π] 的数值验证 + 10 行 REINFORCE + KL 与重要性采样的数值例子。
运行：python 15_reinforce_toy.py   （CPU < 2 秒）
"""
import torch

torch.manual_seed(0)
r = torch.tensor([0.0, 0.0, 1.0, 0.0])            # 4 个"回答"，只有第 2 个奖励为 1

# --- 1. 解析梯度 vs 采样估计 ---
theta = torch.zeros(4, requires_grad=True)         # logits: [4]，初始均匀分布
pi = torch.softmax(theta, 0)
J = (pi * r).sum()                                 # E[r] = Σ π(a) r(a)
g_exact, = torch.autograd.grad(J, theta)
a = torch.multinomial(pi.detach(), 100000, replacement=True)   # [100000] 采样的动作
logp = torch.log_softmax(theta, 0)[a]              # [100000]
g_est, = torch.autograd.grad((r[a] * logp).mean(), theta)       # E[r ∇log π] 的蒙特卡洛估计
print("解析 ∇E[r]        :", [round(v, 4) for v in g_exact.tolist()])
print("采样 E[r∇logπ] 1e5:", [round(v, 4) for v in g_est.tolist()])

# --- 2. 10 行 REINFORCE（带基线） ---
theta = torch.zeros(4, requires_grad=True)
opt = torch.optim.SGD([theta], lr=0.5)
for step in range(1, 201):
    pi = torch.softmax(theta, 0)
    a = torch.multinomial(pi.detach(), 8, replacement=True)    # 一组 G=8 个样本
    adv = r[a] - r[a].mean()                                    # 组均值当基线（GRPO 的雏形）
    loss = -(adv * torch.log_softmax(theta, 0)[a]).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (1, 25, 50, 100, 200):
        print(f"step {step:3d}: π(正确回答)={torch.softmax(theta, 0)[2].item():.3f}")

# --- 3. KL，两 token 词表 ---
p = torch.tensor([0.9, 0.1]); q = torch.tensor([0.5, 0.5])
print(f"KL(p||q)={(p * (p / q).log()).sum():.4f}  KL(q||p)={(q * (q / p).log()).sum():.4f}")

# --- 4. 重要性采样：E_q[(p/q) f] = E_p[f] ---
f = torch.tensor([1.0, 0.0])                       # f = 是否取到 token 0
x = torch.multinomial(q, 100000, replacement=True)
print(f"E_p[f]={(p * f).sum():.4f}  用 q 采样直接平均={f[x].mean():.4f}  乘 ρ=p/q 后={((p / q)[x] * f[x]).mean():.4f}")
