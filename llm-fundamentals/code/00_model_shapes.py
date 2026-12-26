"""00 总览配套：用真实 config.json 数字算形状、参数量、KV 大小，并跑一个极小模型的 prefill + decode 循环。
运行：python 00_model_shapes.py            （正常：prefill + 用 KV 缓存 decode）
      python 00_model_shapes.py --no-cache （练习 3：decode 每步把整段重新 forward）
不写任何文件。
"""
import sys
import torch

NO_CACHE = "--no-cache" in sys.argv

# 来自 HuggingFace 官方 config.json（NousResearch/Meta-Llama-3.1-8B 镜像与 Qwen/Qwen3-8B）
CONFIGS = {
    "Llama-3.1-8B": dict(layers=32, hidden=4096, heads=32, kv_heads=8, head_dim=128,
                         inter=14336, vocab=128256, tied=False),
    "Qwen3-8B": dict(layers=36, hidden=4096, heads=32, kv_heads=8, head_dim=128,
                     inter=12288, vocab=151936, tied=False),
}


def count_params(c):
    d, L = c["hidden"], c["layers"]
    q = d * c["heads"] * c["head_dim"]
    kv = 2 * d * c["kv_heads"] * c["head_dim"]
    o = c["heads"] * c["head_dim"] * d
    mlp = 3 * d * c["inter"]            # gate, up, down（SwiGLU）
    norms = 2 * d
    per_layer = q + kv + o + mlp + norms
    emb = c["vocab"] * d
    head = 0 if c["tied"] else c["vocab"] * d
    return per_layer, L * per_layer + emb + head + d


# ---- 主线：稠密模型 Qwen3-8B 每一步的张量形状（行向量写法 y = xW，W: [in, out]）----
c = CONFIGS["Qwen3-8B"]
D, Hq, Hkv, dh, ff, Vv = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"], c["vocab"]
print("== Qwen3-8B 数据流（B=1；prefill T=1024，decode T=1）")
for T in (1024, 1):
    tag = "prefill" if T > 1 else "decode "
    print(f"  [{tag}] ids [1,{T}] -> 嵌入查表 W_emb[{Vv},{D}] -> x [1,{T},{D}]")
    print(f"  [{tag}] 注意力 ×{c['layers']}: q=x@W_q[{D},{Hq*dh}] -> [1,{Hq},{T},{dh}]；"
          f"k,v=x@W_k/W_v[{D},{Hkv*dh}] -> [1,{Hkv},{T},{dh}]；o=…@W_o[{Hq*dh},{D}] -> [1,{T},{D}]")
    print(f"  [{tag}] MLP ×{c['layers']}: gate/up [{D},{ff}] -> [1,{T},{ff}]，down [{ff},{D}] -> [1,{T},{D}]")
    print(f"  [{tag}] 输出头: 最后位置 [1,{D}] @ W_lm[{D},{Vv}] -> logits [1,{Vv}]")
print()

# ---- 后半程预告：Qwen4-35B-A3B（Qwen/Qwen4-35B-A3B 的 config.json text_config）----
q4 = dict(layers=40, full_attn_every=4, hidden=2048, q_heads=16, kv_heads=2, head_dim=256,
          gdn_v_heads=32, gdn_qk_heads=16, gdn_head_dim=128, experts=256, active=8, shared=1,
          moe_inter=512, vocab=248320)
n_full = q4["layers"] // q4["full_attn_every"]          # 10 层 QSA（全注意力 KV）
n_gdn = q4["layers"] - n_full                            # 30 层 Gated DeltaNet
kv_tok_layer = 2 * q4["kv_heads"] * q4["head_dim"] * 2   # K+V，bf16
state_seq = n_gdn * q4["gdn_v_heads"] * q4["gdn_head_dim"] * q4["gdn_head_dim"] * 4  # fp32 [k_dim, v_dim] 每个 V 头
print("== Qwen4-35B-A3B（后半程预告）")
print(f"  {n_gdn} 层 GDN + {n_full} 层 QSA；QSA 每 token 每层 KV {kv_tok_layer} B，全模型 {kv_tok_layer*n_full} B/token")
for T in (32768, 262144, 1048576):
    print(f"  {T:>7} token：QSA KV(bf16) {kv_tok_layer*n_full*T/2**30:6.2f} GiB，GDN 状态固定 {state_seq/2**20:.0f} MiB")
moe_per_layer = (q4["experts"] + q4["shared"]) * 3 * q4["hidden"] * q4["moe_inter"]
moe_active = (q4["active"] + q4["shared"]) * 3 * q4["hidden"] * q4["moe_inter"]
print(f"  每层 MoE 专家参数 {moe_per_layer/1e6:.0f}M，每 token 只用 {moe_active/1e6:.1f}M（{(q4['active']+1)}/{q4['experts']+1} 个专家）")
print()

for name, c in CONFIGS.items():
    per_layer, total = count_params(c)
    kv_tok = 2 * c["layers"] * c["kv_heads"] * c["head_dim"] * 2   # K 和 V，bf16 每元素 2 字节
    print(f"== {name}")
    print(f"  每层参数 {per_layer/1e6:.1f}M，总参数 {total/1e9:.3f}B")
    print(f"  每 token KV = {kv_tok} 字节 = {kv_tok/1024:.0f} KiB")
    for T in (8192, 131072):
        print(f"  {T:>6} token 的 KV：{kv_tok*T/2**30:.2f} GiB")
    print(f"  decode 每 token 约 2*N FLOPs = {2*total/1e9:.1f} GFLOPs（不含注意力）")

# ---- 极小模型：走一遍 prefill + decode，打印每一步的 shape ----
torch.manual_seed(0)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
V, D, H, L = 1000, 64, 4, 2
hd = D // H
emb = torch.nn.Embedding(V, D).to(dev)
Wqkv = [torch.nn.Linear(D, 3 * D, bias=False).to(dev) for _ in range(L)]
Wo = [torch.nn.Linear(D, D, bias=False).to(dev) for _ in range(L)]
mlp = [torch.nn.Sequential(torch.nn.Linear(D, 4 * D), torch.nn.GELU(), torch.nn.Linear(4 * D, D)).to(dev) for _ in range(L)]
lm_head = torch.nn.Linear(D, V, bias=False).to(dev)


@torch.no_grad()
def forward(ids, cache, verbose=False):
    # ids: [B, T_new]
    x = emb(ids)                                   # x: [B, T_new, D]
    if verbose: print("  embedding ->", tuple(x.shape))
    B, T, _ = x.shape
    for l in range(L):
        q, k, v = Wqkv[l](x).split(D, dim=-1)       # 各 [B, T_new, D]
        q, k, v = (t.view(B, T, H, hd).transpose(1, 2) for t in (q, k, v))  # [B, H, T_new, hd]
        if cache[l] is not None:
            k = torch.cat([cache[l][0], k], dim=2)  # [B, H, T_past+T_new, hd]
            v = torch.cat([cache[l][1], v], dim=2)
        cache[l] = (k, v)
        a = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
        a = a.transpose(1, 2).reshape(B, T, D)      # [B, T_new, D]
        x = x + Wo[l](a)
        x = x + mlp[l](x)
        if verbose: print(f"  layer {l}: q {tuple(q.shape)}, k_cache {tuple(k.shape)}, out {tuple(x.shape)}")
    logits = lm_head(x[:, -1])                      # [B, V]，只要最后一个位置
    if verbose: print("  logits ->", tuple(logits.shape))
    return logits


prompt = torch.randint(0, V, (1, 12), device=dev)   # [1, 12]
cache = [None] * L
print(f"\n设备 {dev}；prefill（一次处理 12 个 token）：")
logits = forward(prompt, cache, verbose=True)
out = []
for step in range(5):
    probs = torch.softmax(logits / 0.8, dim=-1)       # 温度 0.8
    nxt = torch.multinomial(probs, 1)               # [1, 1]
    out.append(nxt.item())
    if NO_CACHE:
        seq = torch.cat([prompt, torch.tensor([out], device=dev)], dim=1)   # [1, 12+k]
        cache = [None] * L                                                   # 丢掉缓存，整段重算
        logits = forward(seq, cache)
        print(f"  无缓存 decode 第 {step+1} 步：q 长度 {seq.shape[1]}，注意力打分矩阵 {seq.shape[1]}x{seq.shape[1]}")
        continue
    logits = forward(nxt, cache, verbose=(step == 0))
    if step == 0: print("  ↑ decode 第 1 步（每次只喂 1 个 token）")
print("生成的 token id：", out, "；最终 KV 长度", cache[0][0].shape[2])
