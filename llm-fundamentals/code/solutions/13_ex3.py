"""13 练习 3：DeltaNet 分块大小 C 对误差和 CPU 耗时的影响（float32，T=1024，d=64）。
运行：python solutions/13_ex3.py
"""
import importlib.util, sys, time, pathlib, torch
sys.argv = [sys.argv[0]]
here = pathlib.Path(__file__).resolve().parent.parent
src = (here / "13_linear_attention.py").read_text().split("# ---------- 2. 关联回忆")[0]
src = src.split("for dt, nm in")[0]            # 只取函数定义，不跑主文件的打印
ns = {}
exec(compile(src, "13_linear_attention.py", "exec"), ns)
rec, chk = ns["deltanet_recurrent"], ns["deltanet_chunkwise"]
torch.manual_seed(0)
T, d = 1024, 64
Q, K, V = (torch.randn(T, d) for _ in range(3))
K = K / K.norm(dim=1, keepdim=True)
beta = torch.rand(T)
t0 = time.perf_counter(); o_ref = rec(Q, K, V, beta); t_rec = time.perf_counter() - t0
print(f"递推（逐 token）: {t_rec*1000:.0f} ms")
for C in [1, 16, 64, 256]:
    t0 = time.perf_counter(); o = chk(Q, K, V, beta, C=C); t = time.perf_counter() - t0
    print(f"C={C:4d}: 串行步数 {T // C:5d}, max|chunk-rec| = {float((o - o_ref).abs().max()):.2e}, {t*1000:.0f} ms")
