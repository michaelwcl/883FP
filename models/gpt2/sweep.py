#!/usr/bin/env python3
"""sweep.py - aggressive size/quality sweep for GPT-2 small on the 486 (laptop only).

Knobs, tried in combination: layer bits/group (attention and MLP separately), output-head
bits/group, vocabulary kept in the output head (most frequent tokens in wikitext-2 train),
dropped layers (least harmful first, ranked one at a time).
Fixed: wte's 8 outlier columns stay fp16 in the head; the input embedding is the full
vocabulary at 4-bit g32, read from disk one row per token (not counted in RAM); the
position table is cut to --ctx rows; perplexity uses --ctx-token windows (the demo context).

Reports wikitext-2 test perplexity on the SAME targets for every config: those inside the
smallest kept vocabulary (so rows compare fairly), plus "cover" = share of all targets the
kept vocabulary can produce, RAM MiB, and an estimated 486 s/token: compute at
--macs multiply-adds/s plus whatever exceeds --budget MiB, streamed at 0.97 MiB/s.
3-bit and 2-bit are assumed to run as fast as 4-bit (unmeasured).
Writes out/sweep.csv, then prints the best configs that fit in --budget and the
speed/quality frontier.

Usage (project root): .venv/bin/python models/gpt2/sweep.py [--budget 46] [--ctx 128]
"""
import argparse, csv, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from datasets import load_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=int, default=32768)
ap.add_argument("--ctx", type=int, default=128)
ap.add_argument("--rank", choices=["wiki", "soda", "mix"], default="mix",
                help="text that ranks the vocabulary for trimming")
ap.add_argument("--budget", type=float, default=46.0, help="MiB of RAM the weights may lock")
ap.add_argument("--macs", type=float, default=1.7e6, help="486 multiply-adds per second")
ap.add_argument("--out", default=os.path.join(HERE, "out", "sweep.csv"))
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False

KEEP_COLS = [496, 430, 36, 314, 374, 442, 6, 703]
LAYER_CFGS = [(4, 32, 4, 32), (4, 64, 4, 64), (4, 128, 4, 128), (4, 32, 3, 16), (4, 32, 3, 32),
              (3, 16, 3, 16), (3, 32, 3, 32), (4, 32, 2, 16)]          # attn bits, group, mlp bits, group
HEAD_CFGS = [(4, 32), (4, 64), (4, 128), (3, 16), (3, 32)]             # head bits, group
VOCABS = [50257, 32768, 24576, 16384, 12288, 8192]
NDROPS = [0, 1, 2, 3, 4]
BATCH = 16

tok = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2").float().eval().to(dev)
V, C = model.config.vocab_size, model.config.n_embd
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
test = tok("\n\n".join(ds["test"]["text"]), return_tensors="pt").input_ids[0, :a.tokens]
wins = test[: len(test) // a.ctx * a.ctx].view(-1, a.ctx).to(dev)       # [N][ctx]

def rank_vocab(how):
    """token ids, most frequent first (ties by id): wikitext-2 train, SODA dialogues, or both (mix)"""
    import itertools
    def freq(texts):
        c = np.zeros(V)
        for i in range(0, len(texts), 5000):
            ids = tok(texts[i:i + 5000])["input_ids"]
            c += np.bincount(np.fromiter(itertools.chain.from_iterable(ids), dtype=np.int64), minlength=V)
        return c / c.sum()
    c = np.zeros(V)
    if how in ("wiki", "mix"):
        c += freq(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
    if how in ("soda", "mix"):
        c += freq(["\n".join(d) for d in load_dataset("allenai/soda", split="train[:100000]")["dialogue"]])
    print(f"vocabulary ranked by {how}: {(c > 0).sum()} distinct tokens seen")
    return np.lexsort((np.arange(V), -c))
order = rank_vocab(a.rank)
print(f"{len(wins)} windows of {a.ctx}")

def quant(w, bits, g):
    """symmetric round-to-nearest, fp16 scale per g weights along each row of w [rows][k]"""
    r, k = w.shape
    qmax = 2 ** (bits - 1) - 1
    x = w.reshape(r, k // g, g)
    s = x.abs().amax(-1, keepdim=True) / qmax
    s = torch.where(s > 0, s, torch.ones_like(s)).half().float()
    return ((x / s).round().clamp(-qmax - 1, qmax) * s).reshape(r, k)

def quant_wte(bits, g):
    W2 = W.clone(); W2[:, KEEP_COLS] = 0
    Q = quant(W2, bits, g); Q[:, KEEP_COLS] = W[:, KEEP_COLS]
    return Q

blocks = list(model.transformer.h)
mats = lambda b: [("attn", b.attn.c_attn), ("attn", b.attn.c_proj), ("mlp", b.mlp.c_fc), ("mlp", b.mlp.c_proj)]
orig = [[m.weight.detach().clone() for _, m in mats(b)] for b in blocks]  # Conv1D: [in][out]
W = model.transformer.wte.weight.detach().clone()
P = model.transformer.wpe.weight.detach().clone()

def set_layers(cfg):
    ab, ag, mb, mg = cfg
    with torch.no_grad():
        for b, ws in zip(blocks, orig):
            for (kind, m), w in zip(mats(b), ws):
                bits, g = (ab, ag) if kind == "attn" else (mb, mg)
                m.weight.copy_(w if bits is None else quant(w.T, bits, g).T)

def set_drop(drop):
    model.transformer.h = torch.nn.ModuleList([b for i, b in enumerate(blocks) if i not in drop])

@torch.no_grad()
def hidden():
    return torch.cat([model.transformer(wins[i:i + BATCH], use_cache=False).last_hidden_state
                      for i in range(0, len(wins), BATCH)])                  # [N][ctx][C], after ln_f

def keep_ids(nv):
    keep = torch.as_tensor(order[:nv].copy(), device=dev)
    if nv < V and not (keep == 50256).any():
        keep[-1] = 50256                                                     # always keep end-of-text
    return keep

common = torch.zeros(V, dtype=torch.bool, device=dev)
common[keep_ids(min(VOCABS))] = True                                       # inside every kept vocabulary

@torch.no_grad()
def ppl(H, head, nv):
    """ppl on the common targets (comparable across rows), share of targets kept"""
    keep = keep_ids(nv)
    remap = torch.full((V,), -1, dtype=torch.long, device=dev); remap[keep] = torch.arange(nv, device=dev)
    Hk = head[keep]
    nll = 0.0; n = kept = tot = 0
    for i in range(0, len(H), BATCH):
        lg = H[i:i + BATCH, :-1] @ Hk.T                                     # [B][ctx-1][nv]
        t = wins[i:i + BATCH, 1:]
        m = common[t]
        nll += F.cross_entropy(lg[m], remap[t[m]], reduction="sum").item()
        n += m.sum().item(); kept += (remap[t] >= 0).sum().item(); tot += t.numel()
    return math.exp(min(nll / n, 700.0)), kept / tot

ATT_N, MLP_N, SMALL = C * 3 * C + C * C, 2 * C * 4 * C, (3 * C + C + 4 * C + C + 4 * C) * 2  # biases + LN fp16
def size_and_time(cfg, nl, hc, nv):
    ab, ag, mb, mg = cfg; hb, hg = hc
    layer = ATT_N * (ab / 8 + 2 / ag) + MLP_N * (mb / 8 + 2 / mg) + SMALL
    head = nv * C * (hb / 8 + 2 / hg) + nv * len(KEEP_COLS) * 2 + (nv * 4 if nv < V else 0)
    fixed = a.ctx * C * (0.5 + 2 / 32) + 2 * C * 2                         # wpe rows + ln_f
    mib = (nl * layer + head + fixed) / 2**20
    macs = nl * (ATT_N + MLP_N) + nv * C
    return mib, macs, macs / a.macs + max(0.0, mib - a.budget) / 0.97

ref = ppl(hidden(), W, V)[0]                                               # unquantized reference
print(f"unquantized, {a.ctx}-token windows: ppl {ref:.2f} (on the {common.sum().item()}-token common vocabulary's targets)")
model.transformer.wte.weight.data.copy_(quant_wte(4, 32))                 # input side, all runs below
model.transformer.wpe.weight.data.copy_(quant(P, 4, 32))

heads = {hc: quant_wte(*hc) for hc in HEAD_CFGS}
set_layers(LAYER_CFGS[0])
H = hidden()
base = ppl(H, heads[HEAD_CFGS[0]], V)[0]
print(f"4-bit g32 everywhere (today's GPT2.BIN): ppl {base:.2f}, "
      f"{size_and_time(LAYER_CFGS[0], 12, HEAD_CFGS[0], V)[0]:.1f} MiB")
rank = []
for l in range(len(blocks)):                                               # one layer dropped at a time
    set_drop([l]); rank.append((ppl(hidden(), heads[HEAD_CFGS[0]], V)[0], l))
set_drop([])
rank.sort()
print("ppl with one layer dropped:", ", ".join(f"L{l} {p:.1f}" for p, l in rank))
drop_order = [l for _, l in rank]

os.makedirs(os.path.dirname(a.out), exist_ok=True)
rows, t0 = [], time.time()
with open(a.out, "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["attn_bits", "attn_g", "mlp_bits", "mlp_g", "head_bits", "head_g", "vocab", "dropped",
                 "cover", "ppl", "mib", "macs", "est_s", "fits"])
    for cfg in LAYER_CFGS:
        set_layers(cfg)
        for nd in NDROPS:
            drop = sorted(drop_order[:nd]); set_drop(drop)
            H = hidden()
            for hc in HEAD_CFGS:
                for nv in VOCABS:
                    p, cover = ppl(H, heads[hc], nv)
                    mib, macs, est = size_and_time(cfg, 12 - nd, hc, nv)
                    r = (*cfg, *hc, nv, " ".join(map(str, drop)) or "-", round(cover, 4), round(p, 2),
                         round(mib, 2), macs, round(est, 1), mib <= a.budget)
                    wr.writerow(r); rows.append(r)
            f.flush()
            print(f"  layers {cfg} drop {drop or '-'}: done ({len(rows)} rows, {time.time() - t0:.0f} s)")
    set_drop([])

fmt = lambda r: (f"attn {r[0]}b/g{r[1]} mlp {r[2]}b/g{r[3]} head {r[4]}b/g{r[5]} vocab {r[6]:>5} "
                 f"drop {r[7]:<8} | cover {r[8]:.3f} ppl {r[9]:8.2f} | {r[10]:5.1f} MiB  ~{r[12]:5.1f} s/token")
print(f"\nreference ppl ({a.ctx}-token windows): unquantized {ref:.2f}, today's 4-bit {base:.2f}")
print(f"\nbest 15 that fit in {a.budget} MiB (by ppl):")
for r in sorted([r for r in rows if r[13]], key=lambda r: r[9])[:15]: print(" ", fmt(r))
print("\nbest that fits, per vocabulary size:")
for nv in VOCABS:
    fit = [r for r in rows if r[13] and r[6] == nv]
    print(" ", fmt(min(fit, key=lambda r: r[9])) if fit else f"vocab {nv}: nothing fits")
print("\nspeed/quality frontier (no faster config has lower ppl):")
best = math.inf
for r in sorted(rows, key=lambda r: (r[12], r[9])):
    if r[9] < best: best = r[9]; print(" ", fmt(r))
print(f"\nall {len(rows)} rows: {a.out}")
