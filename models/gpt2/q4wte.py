#!/usr/bin/env python3
"""q4wte.py - why does 4-bit wte break GPT-2 small? Input side vs output side, and
keeping the final hidden state's outlier dimensions (wte columns) in fp16."""
import copy, math, torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from datasets import load_dataset

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = GPT2TokenizerFast.from_pretrained("gpt2")
base = GPT2LMHeadModel.from_pretrained("gpt2").float().eval().to(dev)
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = tok(text, return_tensors="pt").input_ids[0, :8192]
W = base.transformer.wte.weight.detach().clone()

def q4(w, g=32):
    r, k = w.shape
    x = w.reshape(r, k // g, g)
    s = (x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7).half().float()
    return ((x / s).round().clamp(-8, 7) * s).reshape(r, k)

@torch.no_grad()
def ppl(m):
    nll = n = 0
    for i in range(0, len(ids) - 1, 1024):
        x = ids[i:i + 1024].unsqueeze(0).to(dev)
        nll += m(x, labels=x).loss.item() * (x.shape[1] - 1); n += x.shape[1] - 1
    return math.exp(nll / n)

def run(w_in, w_out):  # untied copy: input embedding and output head set separately
    m = copy.deepcopy(base); m.config.tie_word_embeddings = False
    m.lm_head.weight = torch.nn.Parameter(w_out.clone())
    m.transformer.wte.weight = torch.nn.Parameter(w_in.clone())
    p = ppl(m); del m; return p

with torch.no_grad():   # mean |value| per dimension of the final hidden state (after ln_f)
    acc = torch.zeros(768, device=dev); n = 0
    for i in range(0, 4096, 1024):
        h = base(ids[i:i + 1024][None].to(dev), output_hidden_states=True).hidden_states[-1][0]
        acc += h.abs().sum(0); n += h.shape[0]
    mag = acc / n
top = mag.argsort(descending=True)
print("largest final-state dims:", ", ".join(f"{d}:{mag[d]:.1f}" for d in top[:8].tolist()),
      f"| median {mag.median():.2f}")

Q = q4(W)
print(f"input side only  ppl {run(Q, W):9.2f}")
print(f"output side only ppl {run(W, Q):9.2f}")
for k in (0, 2, 4, 8, 16):
    keep = top[:k]
    W2 = W.clone(); W2[:, keep] = 0          # keep outliers out of the group scales
    Qk = q4(W2); Qk[:, keep] = W[:, keep]    # those columns stay fp16
    print(f"both, {k:2d} fp16 cols ppl {run(Qk, Qk):9.2f}   (+{k * 50257 * 2 / 2**20:.2f} MiB)")
