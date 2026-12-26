"""03 练习 3：激活显存随序列长度 T 的变化（B=8，同一个 TinyGPT 结构）。用法：python solutions/03_ex3.py"""
import importlib.util, os, sys
_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "03_training.py")
_s = importlib.util.spec_from_file_location("t03", _p); t03 = importlib.util.module_from_spec(_s); _s.loader.exec_module(t03)
import torch
MB = 2 ** 20
for T in (256, 512, 1024):
    torch.manual_seed(0)
    model = t03.TinyGPT(T=T).to(t03.DEV)
    idx = torch.randint(0, 4096, (8, T), device=t03.DEV)          # [B=8, T]
    act, _ = t03.saved_activation_bytes(model, idx, ckpt=False)
    print(f"T={T:5d}  激活 = {act/MB:8.1f} MiB   每 token {act/(8*T)/1024:6.1f} KiB")
