#!/usr/bin/env python3
"""q4full.py - GPT-2 small, all matrices 4-bit (group g), wte's K largest final-state
dimensions kept fp16 (they carry huge activations into the output head).
Usage: ../../.venv/bin/python q4full.py [--groups 32 64 128] [--keep 8] [--tokens 32768]"""
import argparse, copy, math, torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--groups", type=int, nargs="+", default=[32, 64, 128])
ap.add_argument("--keep", type=int, default=8)
ap.add_argument("--tokens", type=int, default=32768)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = GPT2TokenizerFast.from_pretrained("gpt2")
base = GPT2LMHeadModel.from_pretrained("gpt2").float().eval().to(dev)
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = tok(text, return_tensors="pt").input_ids[0, :a.tokens]
V = base.config.vocab_size

def q4(w, g):
    r, k = w.shape
    x = w.reshape(r, k // g, g)
    s = (x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7).half().float()
    return ((x / s).round().clamp(-8, 7) * s).reshape(r, k)

@torch.no_grad()
def ppl(m):
    nll = n = 0
    for i in range(0, len(ids) - 1, 1024):
        x = ids[i:i + 1024].unsqueeze(0).to(dev)
        if x.shape[1] < 2: break
        nll += m(x, labels=x).loss.item() * (x.shape[1] - 1); n += x.shape[1] - 1
    return math.exp(nll / n)

with torch.no_grad():   # outlier dims of the final hidden state (after ln_f)
    acc = torch.zeros(base.config.n_embd, device=dev)
    for i in range(0, 4096, 1024):
        acc += base(ids[i:i + 1024][None].to(dev), output_hidden_states=True).hidden_states[-1][0].abs().sum(0)
keep = acc.argsort(descending=True)[:a.keep]
print("fp16 wte columns:", keep.tolist())

def build(g):
    m = copy.deepcopy(base); seen = set(); qn = 0; qbytes = 0
    with torch.no_grad():
        for name, mod in m.named_modules():
            kind = type(mod).__name__
            if kind not in ("Linear", "Conv1D", "Embedding"): continue
            w = mod.weight
            if w.data_ptr() in seen: continue          # lm_head is tied to wte
            seen.add(w.data_ptr())
            t = w.data.T if kind == "Conv1D" else w.data
            if name.endswith("wte"):
                t2 = t.clone(); t2[:, keep] = 0; d = q4(t2, g); d[:, keep] = t[:, keep]
            else:
                d = q4(t, g)
            w.data.copy_(d.T if kind == "Conv1D" else d)
            qn += w.numel(); qbytes += w.numel() / 2 + w.numel() / g * 2
    rest = sum(p.numel() for p in m.parameters()) - qn
    return m, (qbytes + rest * 2 + a.keep * V * 2) / 2**20

prompts = ["The 486 was a computer that", "In a shocking finding, scientists discovered"]
@torch.no_grad()
def samples(m):
    for p in prompts:
        torch.manual_seed(0)
        x = tok(p, return_tensors="pt").input_ids.to(dev)
        y = m.generate(x, max_new_tokens=30, do_sample=True, top_k=40, temperature=0.8,
                       pad_token_id=tok.eos_token_id)
        print("   >", tok.decode(y[0]).replace("\n", " "))

rows = [("fp16", sum(p.numel() for p in base.parameters()) * 2 / 2**20, ppl(base))]
for g in a.groups:
    m, mb = build(g); p = ppl(m); rows.append((f"q4 g{g}+{a.keep}", mb, p))
    print(f"\n== q4 g{g}, {a.keep} fp16 cols  {mb:.1f} MiB  ppl {p:.2f}"); samples(m); del m
print("\nformat        MiB     ppl")
for t, mb, p in rows: print(f"{t:<11} {mb:6.1f} {p:7.2f}")
