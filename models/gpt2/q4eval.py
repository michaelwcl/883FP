#!/usr/bin/env python3
"""q4eval.py - GPT-2 small at plain 4-bit (symmetric round-to-nearest, fp16 scale per group).
Reports size, wikitext-2 perplexity and sample text per group size. Nothing is written.
Usage: ../../.venv/bin/python q4eval.py [--groups 0 128 64 32] [--tokens 32768]  (0 = one scale per row)"""
import argparse, copy, math, torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--groups", type=int, nargs="+", default=[0, 128, 64, 32])
ap.add_argument("--tokens", type=int, default=32768)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"

tok = GPT2TokenizerFast.from_pretrained("gpt2")
base = GPT2LMHeadModel.from_pretrained("gpt2").float().eval().to(dev)
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = tok(text, return_tensors="pt").input_ids[0, :a.tokens]

def q4(w, g):  # w: (rows, k); groups run along k, the dot-product dimension
    r, k = w.shape; g = g or k
    x = w.reshape(r, k // g, g)
    s = (x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7).half().float()
    return ((x / s).round().clamp(-8, 7) * s).reshape(r, k), r * (k // g)

def quantize(m, g):
    m = copy.deepcopy(m); seen = set(); nq = ns = nt = 0
    with torch.no_grad():
        for mod in m.modules():
            kind = type(mod).__name__
            if kind not in ("Linear", "Conv1D", "Embedding"): continue
            w = mod.weight
            if w.data_ptr() in seen: continue          # lm_head is tied to wte
            seen.add(w.data_ptr())
            t = w.data.T if kind == "Conv1D" else w.data   # Conv1D stores (in, out)
            d, n = q4(t, g)
            w.data.copy_(d.T if kind == "Conv1D" else d)
            nq += w.numel(); ns += n; nt += 1
    rest = sum(p.numel() for p in m.parameters()) - nq   # biases, LayerNorm: fp16
    return m, (nq / 2 + ns * 2 + rest * 2) / 2**20, nt

@torch.no_grad()
def ppl(m):
    nll = n = 0
    for i in range(0, len(ids) - 1, 1024):
        x = ids[i:i + 1024].unsqueeze(0).to(dev)
        if x.shape[1] < 2: break
        nll += m(x, labels=x).loss.item() * (x.shape[1] - 1); n += x.shape[1] - 1
    return math.exp(nll / n)

prompts = ["The 486 was a computer that", "In a shocking finding, scientists discovered"]
@torch.no_grad()
def samples(m):
    for p in prompts:
        torch.manual_seed(0)
        x = tok(p, return_tensors="pt").input_ids.to(dev)
        y = m.generate(x, max_new_tokens=30, do_sample=True, top_k=40, temperature=0.8,
                       pad_token_id=tok.eos_token_id)
        print("   >", tok.decode(y[0]).replace("\n", " "))

rows = []
mb = sum(p.numel() for p in base.parameters()) * 2 / 2**20
p = ppl(base); rows.append(("fp16", mb, p))
print(f"\n== fp16  {mb:.1f} MiB  ppl {p:.2f}"); samples(base)
for g in a.groups:
    m, mb, nt = quantize(base, g); p = ppl(m); tag = f"q4 g{g or 'row'}"
    rows.append((tag, mb, p))
    print(f"\n== {tag}  {mb:.1f} MiB  ppl {p:.2f}  ({nt} matrices quantized)"); samples(m); del m

print("\nformat      MiB     ppl")
for t, mb, p in rows: print(f"{t:<9} {mb:6.1f} {p:7.2f}")
