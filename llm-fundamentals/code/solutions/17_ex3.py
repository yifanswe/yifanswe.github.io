"""17 练习 3 参考解答：backward 里出 NaN 时，用 detect_anomaly 定位到具体算子。运行时间 < 5 秒（CPU）。"""
import torch, torch.nn as nn
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 1))
x = torch.randn(4, 16)
def loss_fn(y):                       # 故障：对可能为负/零的数开根号 -> backward 中 0 处梯度为 inf，负数处 NaN
    return torch.sqrt(y).sum()
# 1) 不开 anomaly：只看到梯度里有 NaN，不知道是谁
y = net(x); loss = loss_fn(y); loss.backward()
print("loss =", loss.item(), "| 有 NaN 梯度的参数：",
      [n for n, p in net.named_parameters() if not torch.isfinite(p.grad).all()])
# 2) 开 anomaly：在第一个产生 NaN 的 backward 算子处抛异常，并打印它的 forward 调用栈
net.zero_grad()
try:
    with torch.autograd.detect_anomaly():
        loss_fn(net(x)).backward()
except RuntimeError as e:
    print("detect_anomaly 报错：", str(e).splitlines()[0])
