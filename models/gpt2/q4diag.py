#!/usr/bin/env python3
"""q4diag.py - which part of GPT-2 small breaks at 4-bit? Quantizes one part at a time (g32)."""
import copy, math, torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from datasets import load_dataset

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = GPT2TokenizerFast.from_pretrained("gpt2")
base = GPT2LMHeadModel.from_pretrained("gpt2").float().eval().to(dev)
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = tok(text, return_tensors="pt").input_ids[0, :8192]
print("module types:", sorted({type(m).__name__ for m in base.modules()}))

def q4(w, g):
    r, k = w.shape
    x = w.reshape(r, k // g, g)
    s = (x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7).half().float()
    return ((x / s).round().clamp(-8, 7) * s).reshape(r, k)

def quant_some(pick, g=32):
    m = copy.deepcopy(base); seen = set(); errs = []
    with torch.no_grad():
        for name, mod in m.named_modules():
            kind = type(mod).__name__
            if kind not in ("Linear", "Conv1D", "Embedding") or not pick(name): continue
            w = mod.weight
            if w.data_ptr() in seen: continue
            seen.add(w.data_ptr())
            t = w.data.T if kind == "Conv1D" else w.data
            d = q4(t, g)
            errs.append(((d - t).norm() / t.norm()).item() * 100)
            errs[-1] = (errs[-1], name, tuple(w.shape))
            w.data.copy_(d.T if kind == "Conv1D" else d)
    return m, sorted(errs, reverse=True)

@torch.no_grad()
def ppl(m):
    nll = n = 0
    for i in range(0, len(ids) - 1, 1024):
        x = ids[i:i + 1024].unsqueeze(0).to(dev)
        nll += m(x, labels=x).loss.item() * (x.shape[1] - 1); n += x.shape[1] - 1
    return math.exp(nll / n)

print(f"none      ppl {ppl(base):9.2f}")
for label, pick in [("wte", lambda n: n.endswith("wte")), ("wpe", lambda n: n.endswith("wpe")),
                    ("attn", lambda n: ".attn." in n), ("mlp", lambda n: ".mlp." in n),
                    ("all", lambda n: True)]:
    m, errs = quant_some(pick)
    worst = ", ".join(f"{nm} {tuple(s)} {e:.1f}%" for e, nm, s in errs[:3])
    print(f"{label:<9} ppl {ppl(m):9.2f}   worst: {worst}"); del m
