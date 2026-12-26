"""02_bpe.py — 最小字节级 BPE：训练、编码、解码、特殊 token 与聊天模板

只用标准库 + 本仓库的 tiny Shakespeare。思路与 Karpathy minbpe / GPT-2 一致：
  1) 预切分（pre-tokenization）：用正则把文本切成"词块"，合并不跨词块；
  2) 从 256 个字节出发，反复把出现最多的相邻一对合并成新 token；
  3) 编码时按"合并的先后顺序（rank）"对每个词块重放合并。

用法：python 02_bpe.py          （Apple Silicon 上约 1 分钟）
结果写到 ./out/02_bpe.txt
"""
import argparse
import collections
import os
import re
import time

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tinyshakespeare.txt")
text = open(path, encoding="utf-8").read()
n = int(0.9 * len(text))
train_text, val_text = text[:n], text[n:]
OUT = []
ap = argparse.ArgumentParser()
ap.add_argument("--sizes", default="256,512,1024,2048")   # 练习 5：--sizes 256,512,1024,2048,4096
SIZES = [int(v) for v in ap.parse_args().sizes.split(",")]


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); OUT.append(s)


# GPT-2 预切分正则的简化版：可选前导空格 + 字母串 / 数字串 / 标点串，或空白串
PAT = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")


def train_bpe(txt, vocab_size):
    """返回 merges: {(id_a, id_b): new_id}，按插入顺序就是 rank。"""
    words = collections.Counter(PAT.findall(txt))                     # 词块 -> 出现次数
    seqs = {w: list(w.encode("utf-8")) for w in words}                # 词块 -> 字节 id 列表
    merges = {}
    for new_id in range(256, vocab_size):
        pairs = collections.Counter()
        for w, c in words.items():
            s = seqs[w]
            for a, b in zip(s, s[1:]):
                pairs[(a, b)] += c
        if not pairs:
            break
        best = max(pairs, key=pairs.get)                              # 最常见的相邻对
        merges[best] = new_id
        for w in words:                                               # 在所有词块里执行这次合并
            s, out, i = seqs[w], [], 0
            while i < len(s):
                if i + 1 < len(s) and (s[i], s[i + 1]) == best:
                    out.append(new_id); i += 2
                else:
                    out.append(s[i]); i += 1
            seqs[w] = out
    return merges


def build_vocab(merges):
    vocab = {i: bytes([i]) for i in range(256)}                       # 0..255：原始字节（byte fallback）
    for (a, b), i in merges.items():
        vocab[i] = vocab[a] + vocab[b]
    return vocab


def encode_chunk(b, merges):
    ids = list(b)
    while len(ids) >= 2:                                              # 每次合并 rank 最小（最早学到）的一对
        pair = min(zip(ids, ids[1:]), key=lambda p: merges.get(p, 1 << 30))
        if pair not in merges:
            break
        j, out, i = merges[pair], [], 0
        while i < len(ids):
            if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                out.append(j); i += 2
            else:
                out.append(ids[i]); i += 1
        ids = out
    return ids


def encode(s, merges, special=None):
    """special: {"<|im_start|>": id, ...}；特殊 token 先整体切出来，不参与 BPE。"""
    ids = []
    if special:
        parts = re.split("(" + "|".join(re.escape(k) for k in special) + ")", s)
    else:
        parts = [s]
    for part in parts:
        if special and part in special:
            ids.append(special[part]); continue
        for chunk in PAT.findall(part):
            ids.extend(encode_chunk(chunk.encode("utf-8"), merges))
    return ids


def decode(ids, vocab, inv_special=None):
    inv_special = inv_special or {}
    b = b"".join(inv_special[i].encode() if i in inv_special else vocab[i] for i in ids)
    return b.decode("utf-8", errors="replace")


t0 = time.time()
val_bytes = len(val_text.encode("utf-8"))
log(f"训练语料 {len(train_text.encode()):,} 字节；验证 {val_bytes:,} 字节")
log(f"{'V':>6s} {'val token 数':>12s} {'字节/token':>10s} {'嵌入+输出头参数(D=192)':>22s}")
results = {}
merges_big = train_bpe(train_text, max(SIZES))                        # 一次训练到最大，前缀就是更小的词表
for V in SIZES:
    m = dict(list(merges_big.items())[:V - 256])
    ids = encode(val_text, m)
    results[V] = m
    log(f"{V:6d} {len(ids):12,d} {val_bytes/len(ids):10.2f} {2*V*192:22,d}")
merges = results[1024]
vocab = build_vocab(merges)
log("前 10 次合并:", [vocab[i].decode('utf-8', 'replace') for i in list(merges.values())[:10]])
log("最后 5 个 token:", [vocab[i].decode('utf-8', 'replace') for i in list(merges.values())[-5:]])

# round-trip 与 byte fallback：训练语料里没出现过的字符也能编码，因为 256 个字节都在词表里
for s in ["To be, or not to be", "大模型 🚀 naïve"]:
    ids = encode(s, merges)
    log(f"encode({s!r}) -> {len(ids)} 个 token {ids[:12]}{'…' if len(ids) > 12 else ''}；"
        f"decode 还原一致: {decode(ids, vocab) == s}")
ok = decode(encode(val_text, merges), vocab) == val_text
log(f"整份验证集 round-trip 一致: {ok}")

# 特殊 token 与聊天模板（Qwen3 的 ChatML 格式；id 取本词表之后的位置）
special = {"<|im_start|>": 1024, "<|im_end|>": 1025}
inv = {v: k for k, v in special.items()}
msgs = [("user", "Who art thou?"), ("assistant", "A poor player.")]
chat = "".join(f"<|im_start|>{r}\n{c}<|im_end|>\n" for r, c in msgs)
a = encode(chat, merges, special)
b = encode(chat, merges)                                              # 错误：把特殊 token 当普通文本
log(f"聊天模板 {chat!r}")
log(f"  特殊 token 整体切分: {len(a)} 个 token，含 id 1024 的次数 {a.count(1024)}")
log(f"  当普通文本编码     : {len(b)} 个 token，含 id 1024 的次数 {b.count(1024)}；"
    f"'<|im_start|>' 被拆成 {len(encode('<|im_start|>', merges))} 个普通 token")
# 训练/推理模板不一致：推理时忘了在末尾加 '<|im_start|>assistant\n'（generation prompt）
train_prefix = encode("<|im_start|>user\nWho art thou?<|im_end|>\n<|im_start|>assistant\n", merges, special)
serve_prefix = encode("<|im_start|>user\nWho art thou?<|im_end|>\n", merges, special)
log(f"  训练时 assistant 回答前的前缀 {len(train_prefix)} 个 token；"
    f"推理漏加 generation prompt 后 {len(serve_prefix)} 个——模型要先自己猜 'assistant\\n'")
log(f"总耗时 {time.time()-t0:.1f}s")
os.makedirs("out", exist_ok=True)
open("out/02_bpe.txt", "w").write("\n".join(OUT) + "\n")
