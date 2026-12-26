"""16 练习 2 参考解答：INT4 分组量化的组大小扫描（权重同 16_quantization.py）。运行时间 < 5 秒。"""
import torch
torch.manual_seed(0)
D = 2048
W = torch.randn(D, D) * 0.02
W[torch.rand_like(W) < 1e-4] *= 20          # 与正文脚本相同的权重长尾
def int4_group(w, g):                        # 沿输入维（每列内）每 g 个一组，对称 INT4
    x = w.T.reshape(D, D // g, g)
    s = x.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 7
    return (torch.round(x / s).clamp(-7, 7) * s).reshape(D, D).T
print(f"{'组大小':>6s} {'位/权重(含FP16 scale)':>20s} {'W相对误差':>10s}")
for g in (16, 32, 64, 128, 256, 512, 2048):
    e = ((int4_group(W, g) - W).norm() / W.norm()).item()
    print(f"{g:6d} {4 + 16 / g:20.3f} {e:10.4f}")
