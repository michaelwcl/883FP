#!/usr/bin/env python3
"""
distill.py - step 4: retrain the cut model (step 3's shape) to imitate the baseline.

  python distill.py train --steps 300        quick check: loss falls, speed
  python distill.py train                    full run (default 6000 steps, ~98M tokens)
  python distill.py export --eval            -> out/<tag>/486/ for chatrun, + validation loss

Student = exactly what chatrun computes in step 3: the kept layers (default 0 and 7),
every matrix W as a low-rank product B (A x) (default rank 32), the token embedding a
row of B_e times A_e on the way in and B_e (A_e x) as the output layer. It starts from
the step-3 factors (SVD of the trained weights) and learns from
  loss = alpha * KL(teacher || student) + (1 - alpha) * next-token cross-entropy
with the trained baseline (out/base/hf) as the frozen teacher.
Files: out/<tag>/student.pt (best by validation loss), log.txt, 486/ (export).
"""
import argparse
import math
import os
import shutil
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import export as X                                  # write_model, quantize

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "soda")
EOT, USER, BOT, END = 0, 1, 2, 3


class LowRank(nn.Module):
    """y = B (A x) + b, A [r][in], B [out][r]"""
    def __init__(self, nin, nout, r, bias):
        super().__init__()
        self.A = nn.Parameter(torch.zeros(r, nin))
        self.B = nn.Parameter(torch.zeros(nout, r))
        self.b = nn.Parameter(torch.zeros(nout)) if bias else None

    def forward(self, x):
        y = (x @ self.A.t()) @ self.B.t()
        return y + self.b if self.b is not None else y


class Block(nn.Module):
    def __init__(self, C, H, r):
        super().__init__()
        self.H = H
        self.ln1, self.ln2 = nn.LayerNorm(C, eps=1e-5), nn.LayerNorm(C, eps=1e-5)
        self.qkv = LowRank(C, 3 * C, r, False)
        self.proj = LowRank(C, C, r, True)
        self.fc = LowRank(C, 4 * C, r, True)
        self.fcproj = LowRank(4 * C, C, r, True)

    def forward(self, x):
        Bn, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=-1)
        q, k, v = (t.view(Bn, T, self.H, C // self.H).transpose(1, 2) for t in (q, k, v))
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0)   # GPT-Neo: no 1/sqrt
        x = x + self.proj(o.transpose(1, 2).reshape(Bn, T, C))
        return x + self.fcproj(F.gelu(self.fc(self.ln2(x)), approximate="tanh"))


class Student(nn.Module):
    def __init__(self, C, H, L, V, ctx, r):
        super().__init__()
        self.EA = nn.Parameter(torch.zeros(r, C))            # embedding / output layer factors
        self.EB = nn.Parameter(torch.zeros(V, r))
        self.wpe = nn.Parameter(torch.zeros(ctx, C))
        self.blocks = nn.ModuleList(Block(C, H, r) for _ in range(L))
        self.lnf = nn.LayerNorm(C, eps=1e-5)

    def forward(self, idx):
        x = self.EB[idx] @ self.EA + self.wpe[:idx.size(1)]
        for b in self.blocks:
            x = b(x)
        return (self.lnf(x) @ self.EA.t()) @ self.EB.t()


def svd_factors(w, r):
    """balanced rank-r factors of w: B = U sqrt(S), A = sqrt(S) V^T"""
    u, s, vt = torch.linalg.svd(w.double(), full_matrices=False)
    s = s[:r].sqrt()
    return (s[:, None] * vt[:r]).float(), (u[:, :r] * s).float()


def from_teacher(teacher, keep, r):
    """the student initialised as in step 3 (fp32 factors of the trained weights)"""
    c = teacher.config
    C = c.hidden_size
    st = Student(C, c.num_heads, len(keep), c.vocab_size, c.max_position_embeddings, r)
    sd = teacher.state_dict()
    with torch.no_grad():
        def lr(mod, w, bias=None):
            fa, fb = svd_factors(w, r)
            mod.A.copy_(fa); mod.B.copy_(fb)
            if bias is not None:
                mod.b.copy_(bias)
        fa, fb = svd_factors(sd["transformer.wte.weight"], r)
        st.EA.copy_(fa); st.EB.copy_(fb)
        st.wpe.copy_(sd["transformer.wpe.weight"])
        st.lnf.weight.copy_(sd["transformer.ln_f.weight"]); st.lnf.bias.copy_(sd["transformer.ln_f.bias"])
        for i, l in enumerate(keep):
            h, at, m, b = f"transformer.h.{l}.", f"transformer.h.{l}.attn.attention.", f"transformer.h.{l}.mlp.", st.blocks[i]
            b.ln1.weight.copy_(sd[h + "ln_1.weight"]); b.ln1.bias.copy_(sd[h + "ln_1.bias"])
            b.ln2.weight.copy_(sd[h + "ln_2.weight"]); b.ln2.bias.copy_(sd[h + "ln_2.bias"])
            lr(b.qkv, torch.cat([sd[at + "q_proj.weight"], sd[at + "k_proj.weight"], sd[at + "v_proj.weight"]]))
            lr(b.proj, sd[at + "out_proj.weight"], sd[at + "out_proj.bias"])
            lr(b.fc, sd[m + "c_fc.weight"], sd[m + "c_fc.bias"])
            lr(b.fcproj, sd[m + "c_proj.weight"], sd[m + "c_proj.bias"])
    return st


def load_teacher(name="base"):
    from transformers import GPTNeoForCausalLM
    return GPTNeoForCausalLM.from_pretrained(os.path.join(HERE, "out", name, "hf"),
                                             torch_dtype=torch.float32).eval()


def eval_idx(n_valid, ctx, batches=40, batch=64):
    rng = np.random.default_rng(0)                       # train.py's validation windows
    return [rng.integers(0, n_valid - ctx - 1, batch) for _ in range(batches)]


def get_batch(data, idx, ctx, dev):
    x = torch.from_numpy(np.stack([data[i:i + ctx + 1] for i in idx]).astype(np.int64)).to(dev)
    return x[:, :-1], x[:, 1:]


@torch.no_grad()
def val_loss(model, valid, ctx, dev, amp=True):
    model.eval()
    tot = 0.0
    idxs = eval_idx(len(valid), ctx)
    for idx in idxs:
        x, y = get_batch(valid, idx, ctx, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            lg = model(x)
        tot += F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), y.reshape(-1)).item()
    model.train()
    return tot / len(idxs)


@torch.no_grad()
def reply(model, tk, dev, text="Hi! How are you today?", n=40):
    """greedy reply to one user turn, stops at <|end|>"""
    model.eval()
    ids = [USER] + tk.encode(" " + text, add_special_tokens=False).ids + [BOT]
    out = []
    for _ in range(n):
        t = int(model(torch.tensor([ids + out], device=dev))[0, -1].argmax())
        if t == END:
            break
        out.append(t)
    model.train()
    return out


def train(a):
    from tokenizers import Tokenizer
    dev = "cuda"
    torch.manual_seed(1337)
    rng = np.random.default_rng(1337)
    torch.backends.cuda.matmul.allow_tf32 = True
    trn = np.memmap(os.path.join(DATA, "train.bin"), dtype=np.uint16, mode="r")
    valid = np.memmap(os.path.join(DATA, "valid.bin"), dtype=np.uint16, mode="r")
    tk = Tokenizer.from_file(os.path.join(HERE, "out", "tokenizer.json"))
    out = os.path.join(HERE, "out", a.tag)
    os.makedirs(out, exist_ok=True)

    teacher = load_teacher().to(dev)
    for p in teacher.parameters():
        p.requires_grad_(False)
    keep = [int(k) for k in a.keep.split(",")]
    st = from_teacher(teacher, keep, a.rank).to(dev)
    ctx = teacher.config.max_position_embeddings
    n = sum(p.numel() for p in st.parameters())
    print(f"student: layers {keep}, rank {a.rank}, {n / 1e6:.2f}M params; "
          f"start: validation loss {val_loss(st, valid, ctx, dev):.3f}")
    meta = dict(keep=keep, rank=a.rank, C=teacher.config.hidden_size, H=teacher.config.num_heads,
                V=teacher.config.vocab_size, ctx=ctx)

    decay = [p for p in st.parameters() if p.dim() >= 2]
    other = [p for p in st.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": other, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=True)
    log = open(os.path.join(out, "log.txt"), "a")
    best, t0, t_last, acc, nacc = float("inf"), time.time(), time.time(), 0.0, 0
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1.0, step / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(trn, rng.integers(0, len(trn) - ctx - 1, a.batch), ctx, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                tl = teacher(input_ids=x).logits
            sl = st(x)
        sl, tl = sl.float().reshape(-1, sl.size(-1)), tl.float().reshape(-1, tl.size(-1))
        T = a.temp
        kl = F.kl_div(F.log_softmax(sl / T, -1), F.log_softmax(tl / T, -1), log_target=True,
                      reduction="batchmean") * T * T
        ce = F.cross_entropy(sl, y.reshape(-1))
        loss = a.alpha * kl + (1 - a.alpha) * ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(st.parameters(), 1.0)
        opt.step()
        if step % 10 == 0:
            acc += ce.item(); nacc += 1
        if step % 100 == 0 or step == a.steps:
            dt, t_last = time.time() - t_last, time.time()
            tps = 100 * a.batch * ctx / dt if step % 100 == 0 else 0
            line = (f"step {step}/{a.steps}  ce {acc / max(1, nacc):.3f}  kl {kl.item():.3f}  lr {lr:.2e}  "
                    f"{tps / 1e3:.0f}K tok/s  {(time.time() - t0) / 60:.1f} min"
                    + (f", ~{(a.steps - step) * a.batch * ctx / tps / 60:.0f} min left" if tps else ""))
            print(line); log.write(line + "\n"); log.flush()
            acc, nacc = 0.0, 0
        if step % 500 == 0 or step == a.steps:
            v = val_loss(st, valid, ctx, dev)
            line = f"  validation loss {v:.3f}  reply: {tk.decode(reply(st, tk, dev))!r}"
            if v < best:
                best = v
                torch.save({"model": st.state_dict(), "meta": meta}, os.path.join(out, "student.pt"))
                line += "  (best, saved)"
            print(line); log.write(line + "\n"); log.flush()
    print(f"done: best validation loss {best:.3f} -> {os.path.join(out, 'student.pt')}")


def export(a):
    """student -> chatrun files: int8 factors, fp16 vectors; reference with exactly those values"""
    from tokenizers import Tokenizer
    out = os.path.join(HERE, "out", a.tag)
    ck = torch.load(os.path.join(out, "student.pt"), map_location="cpu")
    m = ck["meta"]
    st = Student(m["C"], m["H"], len(m["keep"]), m["V"], m["ctx"], m["rank"])
    st.load_state_dict(ck["model"])
    st.eval()
    tk = Tokenizer.from_file(os.path.join(HERE, "out", "tokenizer.json"))
    d = os.path.join(out, "486")
    os.makedirs(d, exist_ok=True)

    mats, p = {}, {}
    with torch.no_grad():
        def q8(mod_A, mod_B):                            # int8 factors; the student keeps exactly those values
            packs = []
            for t in (mod_A, mod_B):
                q, s = X.quantize(t.numpy())
                t.copy_(torch.from_numpy(q.astype(np.float32) * s[:, None]))
                packs.append(("q8", q, s))
            return packs

        def f16(t):
            t.copy_(t.half().float())
            return t.numpy().copy()
        mats["wte"] = q8(st.EA, st.EB)
        p["wpe"] = f16(st.wpe)
        for l, b in enumerate(st.blocks):
            p[f"h{l}.ln1_w"], p[f"h{l}.ln1_b"] = f16(b.ln1.weight), f16(b.ln1.bias)
            p[f"h{l}.ln2_w"], p[f"h{l}.ln2_b"] = f16(b.ln2.weight), f16(b.ln2.bias)
            mats[f"h{l}.attn_w"] = q8(b.qkv.A, b.qkv.B)
            mats[f"h{l}.proj_w"] = q8(b.proj.A, b.proj.B); p[f"h{l}.proj_b"] = f16(b.proj.b)
            mats[f"h{l}.fc_w"] = q8(b.fc.A, b.fc.B); p[f"h{l}.fc_b"] = f16(b.fc.b)
            mats[f"h{l}.fcproj_w"] = q8(b.fcproj.A, b.fcproj.B); p[f"h{l}.fcproj_b"] = f16(b.fcproj.b)
        p["lnf_w"], p["lnf_b"] = f16(st.lnf.weight), f16(st.lnf.bias)
    cfg = dict(n_layer=len(m["keep"]), n_head=m["H"], n_embd=m["C"], vocab=m["V"], n_ctx=m["ctx"],
               window=256, local_mask=0)
    X.write_model(os.path.join(d, "MODEL.BIN"), cfg, p, mats, 2, m["rank"])
    for f in ("VOCAB.BIN", "MERGES.BIN", "TOKTEST.BIN"):
        shutil.copy(os.path.join(HERE, "out", f), d)

    ids = [USER] + tk.encode(" " + a.prompt, add_special_tokens=False).ids + [BOT]
    with open(os.path.join(d, "PROMPT.BIN"), "wb") as f:
        f.write(struct.pack("<I", len(ids)) + struct.pack(f"<{len(ids)}I", *ids))
    gen, logits0 = [], None
    with torch.no_grad():                                # fp32 on the CPU, greedy, past <|end|>
        for s in range(a.tokens):
            lg = st(torch.tensor([ids + gen]))[0, -1]
            if s == 0:
                logits0 = lg.numpy()
            gen.append(int(lg.argmax()))
    with open(os.path.join(d, "EXPECT.BIN"), "wb") as f:
        f.write(struct.pack("<II", len(gen), len(logits0)))
        f.write(struct.pack(f"<{len(gen)}I", *gen))
        f.write(np.asarray(logits0, dtype="<f4").tobytes())
    macs = sum(sum(pk[1].size for pk in v) for v in mats.values())
    print(f"{a.tag}: layers {m['keep']}, rank {m['rank']}, ~{macs / 1e6:.2f}M multiply-adds/token; "
          f"MODEL.BIN {os.path.getsize(os.path.join(d, 'MODEL.BIN')) / 1e6:.2f} MB -> {d}")
    print(f"reference: {tk.decode(ids + gen, skip_special_tokens=False)!r}")
    if a.eval:
        valid = np.memmap(os.path.join(DATA, "valid.bin"), dtype=np.uint16, mode="r")
        print(f"validation loss with these weights: {val_loss(st.cuda(), valid, m['ctx'], 'cuda', amp=False):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "export"])
    ap.add_argument("--tag", default="distill_L2r32")
    ap.add_argument("--keep", default="0,7")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--steps", type=int, default=6000, help="training steps")
    ap.add_argument("--tokens", type=int, default=32, help="export: reference tokens")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--alpha", type=float, default=0.5, help="weight of the teacher (KL) loss")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--prompt", default="Hi! How are you today?")
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    else:
        export(a)


if __name__ == "__main__":
    main()
