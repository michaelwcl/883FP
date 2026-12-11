#!/usr/bin/env python3
"""samples.py - sample text from the sweep's finalists, to judge them by eye (laptop only).
Same quantization, vocabulary trimming and layer dropping as sweep.py. Sampling: top-k 40,
temperature 0.8, same seed for every config; the context is cut to the last --ctx tokens.
Usage (project root): .venv/bin/python models/gpt2/samples.py [--tokens 40]"""
import argparse
import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=int, default=40)
ap.add_argument("--ctx", type=int, default=128)
ap.add_argument("--rank", choices=["wiki", "soda", "mix"], default="mix",
                help="text that ranks the vocabulary for trimming")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"

KEEP_COLS = [496, 430, 36, 314, 374, 442, 6, 703]
# name, (attn bits, group, mlp bits, group) or None = unquantized, (head bits, group), vocab, dropped layers
CONFIGS = [("unquantized", None, None, 50257, []),
           ("4-bit g32, today's GPT2.BIN", (4, 32, 4, 32), (4, 32), 50257, []),
           ("24K vocab, drop L1 L3", (4, 64, 4, 64), (4, 128), 24576, [1, 3]),
           ("16K vocab, drop L1", (4, 64, 4, 64), (3, 32), 16384, [1]),
           ("12K vocab, drop L1", (4, 64, 4, 64), (4, 32), 12288, [1]),
           ("8K vocab, drop L1", (4, 32, 4, 32), (4, 32), 8192, [1])]
PROMPTS = ["Hello, my name is",
           "My favorite thing to do on the weekend is",
           "Once upon a time, there was a little robot who",
           "The best way to learn a new language is",
           "The old computer in the basement",
           "I didn't think I would ever say this, but"]

tok = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2").float().eval().to(dev)
V = model.config.vocab_size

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

def quant(w, bits, g):
    r, k = w.shape
    qmax = 2 ** (bits - 1) - 1
    x = w.reshape(r, k // g, g)
    s = x.abs().amax(-1, keepdim=True) / qmax
    s = torch.where(s > 0, s, torch.ones_like(s)).half().float()
    return ((x / s).round().clamp(-qmax - 1, qmax) * s).reshape(r, k)

W = model.transformer.wte.weight.detach().clone()
P = model.transformer.wpe.weight.detach().clone()
def quant_wte(bits, g):
    W2 = W.clone(); W2[:, KEEP_COLS] = 0
    Q = quant(W2, bits, g); Q[:, KEEP_COLS] = W[:, KEEP_COLS]
    return Q

blocks = list(model.transformer.h)
mats = lambda b: [("attn", b.attn.c_attn), ("attn", b.attn.c_proj), ("mlp", b.mlp.c_fc), ("mlp", b.mlp.c_proj)]
orig = [[m.weight.detach().clone() for _, m in mats(b)] for b in blocks]

def setup(cfg, drop):
    with torch.no_grad():
        model.transformer.wte.weight.copy_(W if cfg is None else quant_wte(4, 32))
        model.transformer.wpe.weight.copy_(P if cfg is None else quant(P, 4, 32))
        for b, ws in zip(blocks, orig):
            for (kind, m), w in zip(mats(b), ws):
                if cfg is None: m.weight.copy_(w); continue
                bits, g = cfg[:2] if kind == "attn" else cfg[2:]
                m.weight.copy_(quant(w.T, bits, g).T)
    model.transformer.h = torch.nn.ModuleList([b for i, b in enumerate(blocks) if i not in drop])

def keep_ids(nv):
    keep = torch.as_tensor(order[:nv].copy(), device=dev)
    if nv < V and not (keep == 50256).any():
        keep[-1] = 50256
    return keep

@torch.no_grad()
def generate(prompt, Hk, keep):
    ids = tok(prompt).input_ids
    g = torch.Generator(device=dev).manual_seed(0)
    for _ in range(a.tokens):
        x = torch.tensor([ids[-a.ctx:]], device=dev)
        h = model.transformer(x, use_cache=False).last_hidden_state[0, -1]
        top = ((Hk @ h) / 0.8).topk(40)
        j = top.indices[torch.multinomial(torch.softmax(top.values, -1), 1, generator=g)].item()
        t = keep[j].item()
        if t == 50256: break
        ids.append(t)
    return tok.decode(ids).replace("\n", " ")

for name, cfg, hc, nv, drop in CONFIGS:
    setup(cfg, drop)
    keep = keep_ids(nv)
    Hk = (W if hc is None else quant_wte(*hc))[keep]
    print(f"\n=== {name}")
    for p in PROMPTS:
        print("  >", generate(p, Hk, keep))
