"""01 线性代数速回：练习 1、3、4 参考解答。运行：python 01_exercises.py"""
import torch
torch.manual_seed(0)

print("== 练习 1：GQA 打分（16 个 q 头共享 2 个 k 头）")
B, Hq, Hkv, T, dh = 1, 16, 2, 6, 256
q = torch.randn(B, Hq, T, dh)                     # [B, 16, T, 256]
k = torch.randn(B, Hkv, T, dh)                    # [B, 2, T, 256]
g = Hq // Hkv                                     # 每个 KV 头被 8 个 q 头共享
s_gqa = torch.einsum("bkgqd,bksd->bkgqs", q.view(B, Hkv, g, T, dh), k)    # [B, 2, 8, T, T]
k_rep = k.repeat_interleave(g, dim=1)             # [B, 16, T, 256]，复制 8 次
s_ref = q @ k_rep.transpose(-1, -2)               # [B, 16, T, T]
print("s_gqa", tuple(s_gqa.shape), " 与复制 k 的结果最大差:", (s_gqa.reshape(B, Hq, T, T) - s_ref).abs().max().item())

print("== 练习 2：fp16 下的朴素 / 稳定 softmax")
z = torch.tensor([1000.0, 1001.0, 1002.0], dtype=torch.float16)
print("朴素:", (torch.exp(z) / torch.exp(z).sum()).tolist(),
      " 稳定:", [round(v, 4) for v in (torch.exp(z - z.max()) / torch.exp(z - z.max()).sum()).tolist()])

print("== 练习 3：f(w) = ln(1 + exp(w·x))")
x = torch.tensor([1.0, 2.0, 3.0])
w = torch.tensor([0.5, -0.5, 1.0], requires_grad=True)
f = torch.nn.functional.softplus(w @ x)
f.backward()
s = torch.sigmoid(w.detach() @ x)                 # e^u/(1+e^u)
print("w·x =", (w.detach() @ x).item(), " 系数 =", round(s.item(), 4))
print("autograd:", [round(v, 4) for v in w.grad.tolist()], " 手算:", [round(v, 4) for v in (s * x).tolist()])

print("== 练习 4：QSA 层 Q 投影 prefill 32K token 的 FLOPs")
T, D, out = 32768, 2048, 16 * 256
print(f"2*T*D*out = {2*T*D*out:.4e} FLOPs = {2*T*D*out/1e9:.1f} GFLOPs")

print("== 练习 5：带 L2 项的矩阵梯度")
Xb, Yb, lam = torch.randn(5, 4), torch.randn(5, 3), 0.1
Wr = torch.randn(4, 3, requires_grad=True)      # W: [in=4, out=3]
(0.5 * ((Xb @ Wr - Yb) ** 2).sum() + 0.5 * lam * (Wr ** 2).sum()).backward()
ref = Xb.T @ (Xb @ Wr.detach() - Yb) + lam * Wr.detach()
print("grad shape", tuple(Wr.grad.shape), " 与 X^T(XW-Y)+λW 最大差:", (Wr.grad - ref).abs().max().item())
