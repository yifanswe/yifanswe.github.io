"""
15_grpo.py —— 后训练最小闭环：SFT 损失掩码 + GRPO（组采样、组内归一化优势、裁剪目标 + KL）
+ 训练/推理数值不一致（logprob mismatch）与截断重要性采样（TIS）演示。

任务：一位数加法 "a+b="（a、b 取 0–9，共 100 题）-> 答案数字串，答案由程序校验（可验证奖励，verifiable reward）。
策略：一个 2 层的小 GPT（约 0.1M 参数），先做少量 SFT 让它"会格式、半会算"，再用 GRPO 拉高正确率。

运行：python 15_grpo.py [--no-mask] [--sft-only]   （Apple Silicon CPU 约 10–20 秒）
  --no-mask ：练习 1，prompt token 也算 SFT 损失
  --sft-only：只跑 SFT 并打印 GRPO 前的贪心准确率
"""
import argparse, math, random, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--no-mask", action="store_true")
ap.add_argument("--sft-only", action="store_true")
ap.add_argument("--dynamic", action="store_true", help="练习 3：过采样 2x，只保留有效组")
ap.add_argument("--beta", type=float, default=0.04)
ap.add_argument("--mu", type=int, default=2)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--token-loss", action="store_true", help="练习 4：DAPO 式 token 级平均")
ARGS = ap.parse_args()
torch.manual_seed(0); random.seed(0)
dev = "cpu"  # 模型很小，CPU 比 mps 的启动/同步开销更划算

# ---------------- 词表与对话模板（chat template） ----------------
SPECIAL = ["<pad>", "<user>", "<asst>", "<eos>"]
CHARS = list("0123456789+=")
itos = SPECIAL + CHARS
stoi = {s: i for i, s in enumerate(itos)}
PAD, USER, ASST, EOS = (stoi[s] for s in SPECIAL)
V = len(itos)

def render(a, b):
    """模板：<user>a+b=<asst>  —— 这一段是 prompt；答案 + <eos> 是 response。"""
    return [USER] + [stoi[c] for c in f"{a}+{b}="] + [ASST]

def answer_ids(a, b):
    return [stoi[c] for c in str(a + b)] + [EOS]

def decode(ids):
    return "".join(itos[i] for i in ids)

# ---------------- 小 GPT ----------------
class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.attn = nn.MultiheadAttention(d, h, batch_first=True)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(s, x, mask):
        y = s.ln1(x)
        x = x + s.attn(y, y, y, attn_mask=mask, need_weights=False)[0]
        return x + s.mlp(s.ln2(x))

class TinyGPT(nn.Module):
    def __init__(s, d=64, h=4, L=2, T=16):
        super().__init__()
        s.tok, s.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        s.blocks = nn.ModuleList([Block(d, h) for _ in range(L)])
        s.ln, s.head = nn.LayerNorm(d), nn.Linear(d, V)
    def forward(s, idx):                      # idx: [B, T]
        B, T = idx.shape
        x = s.tok(idx) + s.pos(torch.arange(T, device=idx.device))  # x: [B, T, d]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=idx.device), 1)
        for blk in s.blocks:
            x = blk(x, mask)
        return s.head(s.ln(x))                 # logits: [B, T, V]

def pad_batch(seqs):
    T = max(len(x) for x in seqs)
    return torch.tensor([x + [PAD] * (T - len(x)) for x in seqs], device=dev)

# ======================= 1. SFT：只在 response token 上算损失 =======================
def sft_batch(pairs):
    """返回 input [B,T-1]、labels [B,T-1]（prompt 与 pad 位置为 -100）"""
    seqs, labs = [], []
    for a, b in pairs:
        p, r = render(a, b), answer_ids(a, b)
        full = p + r
        lab = [-100] * len(p) + r              # 对齐 full：prompt 位置不算损失
        if ARGS.no_mask:
            lab = full[:]                      # 练习 1：不掩码，prompt 也算损失
        seqs.append(full); labs.append(lab)
    T = max(map(len, seqs))
    x = torch.tensor([s + [PAD] * (T - len(s)) for s in seqs], device=dev)
    y = torch.tensor([l + [-100] * (T - len(l)) for l in labs], device=dev)
    return x[:, :-1], y[:, 1:]                 # 下一个 token 预测：输入去尾，标签去头

print("=== 1. SFT 损失掩码 ===")
x, y = sft_batch([(7, 8)])
print("token   :", [itos[i] for i in x[0].tolist()])
print("label   :", [itos[i] if i >= 0 else "-100" for i in y[0].tolist()])
policy = TinyGPT().to(dev)
print(f"参数量   : {sum(p.numel() for p in policy.parameters()):,}")
with torch.no_grad():
    logits = policy(x)                         # [1, T-1, V]
    loss_masked = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), ignore_index=-100)
    y_all = torch.cat([x[:, 1:], y[:, -1:]], 1)  # 不掩码：每个位置都预测下一个 token
    loss_all = F.cross_entropy(logits.reshape(-1, V), y_all.reshape(-1))
print(f"随机初始化: 掩码后损失(只算 {int((y>=0).sum())} 个 response token) = {loss_masked:.4f}; "
      f"不掩码(算全部 {y.numel()} 个 token) = {loss_all:.4f};  ln(V)={math.log(V):.4f}")

ALL = [(a, b) for a in range(10) for b in range(10)]
random.shuffle(ALL)
SFT_SET = ALL[:60]                             # SFT 只见 60 道题
SFT_STEPS = 80
opt = torch.optim.AdamW(policy.parameters(), lr=2e-3)
for step in range(SFT_STEPS):
    x, y = sft_batch(random.choices(SFT_SET, k=32))
    loss = F.cross_entropy(policy(x).reshape(-1, V), y.reshape(-1), ignore_index=-100)
    opt.zero_grad(); loss.backward(); opt.step()
print(f"SFT {SFT_STEPS} 步后 loss = {loss.item():.4f}")

# ======================= 2. 采样（rollout）与校验器（verifier） =======================
@torch.no_grad()
def rollout(model, prompts, temp=1.0, max_new=4, dtype=torch.float32):
    """prompts: list[list[int]] 等长；返回 responses(list[list[int]]) 与采样时的逐 token logprob"""
    m = model if dtype == torch.float32 else model.to(dtype)
    idx = torch.tensor(prompts, device=dev)                  # [N, Tp]
    N = idx.shape[0]
    done = torch.zeros(N, dtype=torch.bool, device=dev)
    out, lps = [[] for _ in range(N)], [[] for _ in range(N)]
    for _ in range(max_new):
        logits = m(idx)[:, -1].float() / temp                # [N, V]
        logp = F.log_softmax(logits, -1)
        tok = torch.multinomial(logp.exp(), 1)               # [N, 1]
        for i in range(N):
            if not done[i]:
                out[i].append(tok[i, 0].item()); lps[i].append(logp[i, tok[i, 0]].item())
        done |= tok[:, 0] == EOS
        idx = torch.cat([idx, tok], 1)
        if done.all(): break
    if dtype != torch.float32: model.float()
    return out, lps

def verifier(a, b, resp):
    """规则奖励：去掉 <eos> 后的字符串等于正确答案且以 <eos> 结尾得 1，否则 0"""
    return 1.0 if resp == answer_ids(a, b) else 0.0

@torch.no_grad()
def greedy_acc(model, probs):
    idx = torch.tensor([render(a, b) for a, b in probs], device=dev)
    for _ in range(4):
        idx = torch.cat([idx, model(idx)[:, -1].argmax(-1, keepdim=True)], 1)
    ok = 0
    for (a, b), row in zip(probs, idx[:, 6:].tolist()):
        r = row[: row.index(EOS) + 1] if EOS in row else row
        ok += r == answer_ids(a, b)
    return ok / len(probs)

# ======================= 3. GRPO =======================
def seq_logprobs(model, prompts, resps):
    """训练端重新算 response 每个 token 的 log π(o_t | q, o_<t)。返回 logp [N, R] 与 mask [N, R]"""
    seqs = [p + r for p, r in zip(prompts, resps)]
    x = pad_batch(seqs)                                       # [N, T]
    logits = model(x[:, :-1])                                 # [N, T-1, V]
    logp_all = F.log_softmax(logits.float(), -1)
    tgt = x[:, 1:]
    lp = logp_all.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)   # [N, T-1]
    Tp = len(prompts[0]); R = max(len(r) for r in resps)
    lp = lp[:, Tp - 1: Tp - 1 + R]                            # 只取 response 段: [N, R]
    mask = torch.zeros_like(lp)
    for i, r in enumerate(resps): mask[i, : len(r)] = 1
    return lp, mask

def group_advantage(r, eps=1e-6):
    """r: [Q, G] -> A: [Q, G]；组内减均值除标准差。全对/全错的组 A=0。"""
    return (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + eps)

print("\n=== 2. GRPO 例：一组 G=8 的奖励与优势 ===")
r_demo = torch.tensor([[1., 0, 0, 1, 0, 0, 0, 1]])
print("rewards :", r_demo[0].tolist())
print("advant. :", [round(v, 3) for v in group_advantage(r_demo)[0].tolist()])

ref = TinyGPT().to(dev); ref.load_state_dict(policy.state_dict()); ref.eval()   # 参考策略 = SFT 模型
for p in ref.parameters(): p.requires_grad_(False)

Q, G, EPS, BETA, MU, STEPS = 16, 8, 0.2, ARGS.beta, ARGS.mu, 300       # 每步 16 道题 × 每题 8 个回答；每批数据做 MU 次梯度更新
opt = torch.optim.AdamW(policy.parameters(), lr=ARGS.lr)
print("\n=== 3. GRPO 训练（全部 100 道题；SFT 只见过其中 60 道） ===")
print(f"step  训练奖励(区间均值)  有效组比例  greedy准确率(全100题)  KL(π||ref)  裁剪比例")
print(f"   0      -          -         {greedy_acc(policy, ALL):.2f}")
if ARGS.sft_only:
    print(f"[sft-only] no_mask={ARGS.no_mask}: SFT 见过的 60 题贪心准确率 {greedy_acc(policy, SFT_SET):.2f}，"
          f"未见过的 40 题 {greedy_acc(policy, ALL[60:]):.2f}")
    sys.exit(0)
t0 = time.time(); hist = []; n_sampled = 0
for step in range(1, STEPS + 1):
    probs = random.choices(ALL, k=2 * Q if ARGS.dynamic else Q)
    prompts = [render(a, b) for a, b in probs for _ in range(G)]           # Q*G 条
    policy.eval(); resps, _ = rollout(policy, prompts); policy.train()
    rew = torch.tensor([verifier(a, b, resps[i * G + j]) for i, (a, b) in enumerate(probs)
                        for j in range(G)]).view(len(probs), G)             # [Q, G]
    n_sampled += len(prompts)
    if ARGS.dynamic:                                                        # 只保留 std>0 的组，最多 Q 组
        keep = [i for i in range(len(probs)) if rew[i].std() > 0][:Q] or [0]
        probs = [probs[i] for i in keep]
        prompts = [prompts[i * G + j] for i in keep for j in range(G)]
        resps = [resps[i * G + j] for i in keep for j in range(G)]
        rew = rew[keep]
    A = group_advantage(rew).view(-1, 1)                                    # [Q*G, 1] 广播到每个 token
    with torch.no_grad():
        old_lp, mask = seq_logprobs(policy, prompts, resps)                 # π_old，[N, R]
        ref_lp, _ = seq_logprobs(ref, prompts, resps)
    for _ in range(MU):
        lp, _ = seq_logprobs(policy, prompts, resps)
        ratio = (lp - old_lp).exp()
        surr = torch.min(ratio * A, ratio.clamp(1 - EPS, 1 + EPS) * A)
        d = ref_lp - lp
        kl = d.exp() - d - 1                                                # DeepSeekMath 式(4) 的无偏估计，恒 ≥ 0
        per_tok = -(surr - BETA * kl)
        # 原版 GRPO：先在每个回答内按 token 平均，再在回答间平均
        loss = ((per_tok * mask).sum(1) / mask.sum(1)).mean()
        if ARGS.token_loss:
            loss = (per_tok * mask).sum() / mask.sum()                      # DAPO：所有 token 一起平均
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
    hist.append((rew.mean().item(), (rew.std(1) > 0).float().mean().item()))
    if step % 30 == 0 or step == 1:
        clipped = (((ratio < 1 - EPS) | (ratio > 1 + EPS)).float() * mask).sum() / mask.sum()
        rm = sum(h[0] for h in hist) / len(hist); valid = sum(h[1] for h in hist) / len(hist); hist = []
        klm = ((kl * mask).sum() / mask.sum()).item()
        print(f"{step:4d}    {rm:.3f}     {valid:.2f}          {greedy_acc(policy, ALL):.2f}"
              f"             {klm:.4f}     {clipped:.3f}")
print(f"GRPO {STEPS} 步用时 {time.time() - t0:.1f}s，累计采样回答 {n_sampled} 条")

# ======================= 4. 训练/推理数值不一致 + TIS =======================
print("\n=== 4. 采样端用 bfloat16、训练端用 float32：同一权重、同一回答，logprob 不同 ===")
probs = random.choices(ALL, k=64)
prompts = [render(a, b) for a, b in probs]
policy.eval()
resps, samp_lp = rollout(policy, prompts, dtype=torch.bfloat16)   # "推理引擎"：bf16
with torch.no_grad():
    train_lp, mask = seq_logprobs(policy, prompts, resps)         # "训练引擎"：fp32
s = torch.zeros_like(train_lp)
for i, l in enumerate(samp_lp): s[i, : len(l)] = torch.tensor(l)
diff = (train_lp - s) * mask
ratio = (train_lp - s).exp()[mask.bool()]                          # π_learner / π_sampler
print(f"response token 数 {int(mask.sum())}; |Δlogprob| 均值 {diff.abs().sum()/mask.sum():.2e}, 最大 {diff.abs().max():.2e}")
print(f"ratio π_train/π_sample: min {ratio.min():.4f}  max {ratio.max():.4f}")
C = 2.0
print(f"TIS 权重 = min(ratio, C={C})：被截断的 token 数 {(ratio > C).sum().item()}；"
      f"权重均值 {ratio.clamp(max=C).mean():.4f}")

# ======================= 5. DPO 损失（同一对数据，在 ref 与 GRPO 后的策略上各算一次） =======================
def dpo_loss(pol, refm, prompt, y_w, y_l, beta=0.1):
    """L = -log σ( β[(log π(y_w)-log π_ref(y_w)) - (log π(y_l)-log π_ref(y_l))] )，log π(y) = Σ_t log π(y_t|...)"""
    with torch.no_grad():
        lp, m = seq_logprobs(pol, [prompt, prompt], [y_w, y_l]); lr_, _ = seq_logprobs(refm, [prompt, prompt], [y_w, y_l])
    s_pol, s_ref = (lp * m).sum(1), (lr_ * m).sum(1)          # [2]：选中/拒绝回答的序列 logprob
    margin = beta * ((s_pol[0] - s_ref[0]) - (s_pol[1] - s_ref[1]))
    return -F.logsigmoid(margin).item(), margin.item()
print("\n=== 5. DPO 损失：prompt 7+8=，y_w='15<eos>'，y_l='14<eos>' ===")
pr = render(7, 8); yw = answer_ids(7, 8); yl = [stoi["1"], stoi["4"], EOS]
l0, m0 = dpo_loss(ref, ref, pr, yw, yl)
print("π=ref 时        : loss %.4f (ln2=%.4f), margin %.4f" % (l0, math.log(2), m0))
print("π=GRPO 后策略时 : loss %.4f, margin %.4f" % dpo_loss(policy, ref, pr, yw, yl))
