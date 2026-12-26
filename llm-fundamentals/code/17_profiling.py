"""17 性能分析、调试与评测：在 Mac（MPS/CPU）上跑一遍真实的排查流程。

运行：python 17_profiling.py        （约 30–90 秒）
输出：./out/17_trace.json（拖进 https://ui.perfetto.dev 或 chrome://tracing 查看）
内容：
  1. torch.profiler 采一个小 Transformer 的 forward，打印按耗时排序的算子表，导出时间线
  2. "启动受限"演示：同样的计算量，拆成很多小 kernel vs 一个大 kernel
  3. 显存账本：MPS/CPU 上的已分配/驱动占用，对照手算参数字节
  4. NaN / loss 尖峰排查：forward hook 逐层记录激活范数，定位第一个出问题的层
  5. 回归验证：同一模型 FP32 vs BF16，比较贪心 token、logits 最大差、KL
"""
import os, time, math
import torch, torch.nn as nn, torch.nn.functional as F

torch.manual_seed(0)
OUT = os.path.join(os.getcwd(), "out"); os.makedirs(OUT, exist_ok=True)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", dev, "| torch", torch.__version__)

def sync():
    if dev == "mps": torch.mps.synchronize()

# ------------------------------------------------------------ 一个小 GPT（与 02 篇同结构，缩小尺寸）
class Block(nn.Module):
    def __init__(s, D, H):
        super().__init__(); s.H = H
        s.ln1, s.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        s.qkv, s.proj = nn.Linear(D, 3 * D), nn.Linear(D, D)
        s.fc1, s.fc2 = nn.Linear(D, 4 * D), nn.Linear(4 * D, D)
    def forward(s, x):                                   # x: [B, T, D]
        B, T, D = x.shape
        q, k, v = s.qkv(s.ln1(x)).view(B, T, 3, s.H, D // s.H).permute(2, 0, 3, 1, 4)  # 各 [B,H,T,d_h]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)                     # [B,H,T,d_h]
        x = x + s.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + s.fc2(F.gelu(s.fc1(s.ln2(x))))

class GPT(nn.Module):
    def __init__(s, V=8192, D=512, H=8, L=6):
        super().__init__()
        s.emb = nn.Embedding(V, D); s.blocks = nn.ModuleList(Block(D, H) for _ in range(L))
        s.lnf = nn.LayerNorm(D); s.head = nn.Linear(D, V, bias=False)
    def forward(s, idx):                                 # idx: [B, T] -> logits [B, T, V]
        x = s.emb(idx)
        for b in s.blocks: x = b(x)
        return s.head(s.lnf(x))

model = GPT().to(dev).eval()
n_params = sum(p.numel() for p in model.parameters())
print(f"参数量 {n_params/1e6:.2f} M，FP32 权重 {n_params*4/2**20:.1f} MiB")
idx = torch.randint(0, 8192, (8, 256), device=dev)       # B=8, T=256

# ------------------------------------------------------------ 1. torch.profiler
from torch.profiler import profile, ProfilerActivity, record_function
with torch.no_grad():
    for _ in range(3): model(idx)                       # 预热：首次调用含编译/分配开销，不要计入
    sync()
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
        for i in range(5):
            with record_function(f"step{i}"):
                model(idx); sync()
print("\n== 1. torch.profiler：按 self CPU 时间排序的前 12 个算子 ==")
print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=12, max_name_column_width=38))
prof.export_chrome_trace(os.path.join(OUT, "17_trace.json"))
print("时间线已写出 ./out/17_trace.json")

# 用 wall clock 校验 profiler 之外的真实步时，并估 MFU（相对本机实测峰值，见 05 篇）
with torch.no_grad():
    sync(); t0 = time.perf_counter()
    for _ in range(10): model(idx)
    sync(); dt = (time.perf_counter() - t0) / 10
B, T = idx.shape; L, D, V = 6, 512, 8192
flops = 2 * B * T * (n_params - V * D) + 2 * B * L * T * T * D * 2 / 2   # 线性层 2·N·tokens + 因果注意力 (QK^T 与 PV 各 2·T²·D，因果减半)
print(f"forward 实测 {dt*1e3:.1f} ms/步，约 {flops/1e9:.1f} GFLOP，达到 {flops/dt/1e12:.2f} TFLOP/s")

# ------------------------------------------------------------ 2. 启动受限演示
print("\n== 2. 启动受限：同样 2^20 个元素做加法 ==")
x = torch.randn(2 ** 20, device=dev)
def many_small():
    for c in x.split(1024): c.add_(1.0)                  # 1024 次 kernel 启动，每次 1024 元素
def one_big(): x.add_(1.0)                               # 1 次启动
for fn in (many_small, one_big):
    fn(); sync(); t0 = time.perf_counter()
    for _ in range(5): fn()
    sync(); print(f"{fn.__name__:10s} {(time.perf_counter()-t0)/5*1e3:8.3f} ms")

# ------------------------------------------------------------ 3. 显存账本
print("\n== 3. 显存账本 ==")
if dev == "mps":
    torch.mps.empty_cache()
    a0, d0 = torch.mps.current_allocated_memory(), torch.mps.driver_allocated_memory()
    print(f"模型加载后：current_allocated {a0/2**20:.1f} MiB，driver_allocated {d0/2**20:.1f} MiB")
    with torch.no_grad():
        logits = model(idx)
    a1 = torch.mps.current_allocated_memory()
    print(f"forward 后保留 logits：current_allocated {a1/2**20:.1f} MiB（+{(a1-a0)/2**20:.1f}）；"
          f"logits [8,256,8192] FP32 手算 {8*256*8192*4/2**20:.1f} MiB")
    del logits; torch.mps.empty_cache()
    print(f"释放后：current_allocated {torch.mps.current_allocated_memory()/2**20:.1f} MiB")
else:
    print("CPU：用 tracemalloc/psutil 看 RSS；CUDA 上用 torch.cuda.memory_summary()")

# ------------------------------------------------------------ 4. NaN / 尖峰定位
print("\n== 4. 逐层激活范数 hook：定位第一个出问题的层 ==")
stats = []
def hook(name):
    def f(mod, inp, out):
        o = out if torch.is_tensor(out) else out[0]
        stats.append((name, o.float().abs().amax().item(), bool(torch.isfinite(o).all())))   # (名字, 最大绝对值, 是否全有限)
    return f
hs = [m.register_forward_hook(hook(n)) for n, m in model.named_modules() if isinstance(m, (nn.Linear, nn.LayerNorm, Block))]
with torch.no_grad():
    model.blocks[3].fc1.weight[0, :] *= 1e38              # 人为制造故障：第 3 块 fc1 一行权重被放大（模拟坏的更新/溢出）
    model(idx[:1, :32])
    model.blocks[3].fc1.weight[0, :] /= 1e38
for h in hs: h.remove()
first_bad = next((s for s in stats if not s[2] or s[1] > 1e4), None)        # 阈值：正常激活 max|x| 在 1e1 量级
for n, rms, ok in stats:
    if n.startswith("blocks.2.fc2") or n.startswith("blocks.3") or n == "blocks.2":
        print(f"{n:16s} max|x|={rms:10.3e} finite={ok}")
print("第一个异常模块：", first_bad[0] if first_bad else None)

# ------------------------------------------------------------ 5. 回归验证：FP32 vs BF16
print("\n== 5. 回归验证：同一权重 FP32 vs BF16 ==")
torch.manual_seed(1)
prompt = torch.randint(0, 8192, (4, 64), device=dev)
def greedy(m, p, n=32):
    out = p
    with torch.no_grad():
        for _ in range(n):
            nxt = m(out)[:, -1].float().argmax(-1, keepdim=True); out = torch.cat([out, nxt], 1)
    return out[:, p.shape[1]:]
m32 = model; m16 = GPT().to(dev).eval(); m16.load_state_dict(model.state_dict()); m16 = m16.to(torch.bfloat16)
with torch.no_grad():
    l32 = m32(prompt).float(); l16 = m16(prompt).float()
lp32, lp16 = F.log_softmax(l32, -1), F.log_softmax(l16, -1)
kl = (lp32.exp() * (lp32 - lp16)).sum(-1)                  # 每个位置的 KL(p32 || p16)：[4, 64]
print(f"logits 最大绝对差 {(l32-l16).abs().max().item():.4f}；逐位置 KL 均值 {kl.mean().item():.2e}，最大 {kl.max().item():.2e}")
print(f"teacher-forcing 下 argmax 一致率 {(l32.argmax(-1)==l16.argmax(-1)).float().mean().item()*100:.2f}%")
g32, g16 = greedy(m32, prompt), greedy(m16, prompt)
same = (g32 == g16)
first_div = [int((~r).nonzero()[0]) if (~r).any() else None for r in same]
print(f"贪心生成 32 token：逐 token 一致率 {same.float().mean().item()*100:.1f}%，每条首次分叉位置 {first_div}")
print("FP32 两次运行是否逐位相同：", torch.equal(m32(prompt), m32(prompt)))
