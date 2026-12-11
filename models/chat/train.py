#!/usr/bin/env python3
"""
train.py - trains the chat model on the SODA tokens from prep.py.

GPT-Neo architecture (all global attention), so the TinyStories tools carry over:
export -> tsrun (exact check vs PyTorch) -> llmviz.

  python train.py --steps 300     quick check: loss falls, speed, time for a full run
  python train.py                 full run: one pass over SODA (~193M tokens)
  python train.py --resume        continue from out/<name>/ckpt.pt

Defaults = the step-1 baseline: 384 wide, 8 layers, 6 heads, context 256, vocab 4096
(output layer tied to the token embedding), no dropout, bf16 on the GPU.
Writes out/<name>/: log.txt, ckpt.pt (latest, resumable), hf/ (best by validation
loss, Hugging Face format, for the export).
"""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "soda")
EOT, USER, BOT, END = 0, 1, 2, 3
VOCAB = 4096
MACS_PER_S_486 = 0.77e6        # measured with TinyStories on the DX-33
FREE_RAM_486 = 28e6            # bytes left for a model


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="base")
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--ctx", type=int, default=256)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--steps", type=int, default=0, help="0 = one pass over the training tokens")
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--min-lr", type=float, default=8e-5)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-batches", type=int, default=40)
    p.add_argument("--compile", action="store_true", help="torch.compile the model (faster, slow start)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


def make_model(a):
    from transformers import GPTNeoConfig, GPTNeoForCausalLM
    cfg = GPTNeoConfig(
        vocab_size=VOCAB, max_position_embeddings=a.ctx, hidden_size=a.width,
        num_layers=a.layers, num_heads=a.heads, attention_types=[[["global"], a.layers]],
        window_size=256, intermediate_size=None, activation_function="gelu_new",
        resid_dropout=0.0, embed_dropout=0.0, attention_dropout=0.0,
        layer_norm_epsilon=1e-5, bos_token_id=EOT, eos_token_id=END, tie_word_embeddings=True)
    return GPTNeoForCausalLM(cfg)


def describe(model, a):
    n = sum(p.numel() for p in model.parameters())
    emb = VOCAB * a.width + a.ctx * a.width
    macs = (n - emb) + VOCAB * a.width              # the layers + the output layer, per token
    mb = n * 2
    print(f"model: {n / 1e6:.1f}M params, fp16 {mb / 1e6:.1f} MB "
          f"({'more' if mb > FREE_RAM_486 else 'less'} than the 486's ~28 MB free RAM); "
          f"{macs / 1e6:.1f}M multiply-adds/token = ~{macs / MACS_PER_S_486:.0f} s/token of compute on the 486")


def lr_at(step, a, total):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    t = min(1.0, (step - a.warmup) / max(1, total - a.warmup))
    return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * t))


def get_batch(data, idx, a, dev):
    x = np.stack([data[i:i + a.ctx + 1] for i in idx]).astype(np.int64)
    x = torch.from_numpy(x).pin_memory().to(dev, non_blocking=True)
    return x[:, :-1], x[:, 1:]


def loss_of(model, x, y):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=x).logits
    return F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1))


@torch.no_grad()
def evaluate(model, data, idx_sets, a, dev):
    model.eval()
    tot = sum(loss_of(model, *get_batch(data, idx, a, dev)).item() for idx in idx_sets)
    model.train()
    return tot / len(idx_sets)


@torch.no_grad()
def sample(model, tk, dev, text="Hi! How are you today?", n=40):
    """greedy reply to one user turn, stops at <|end|>"""
    model.eval()
    ids = [USER] + tk.encode(" " + text, add_special_tokens=False).ids + [BOT]
    out = []
    for _ in range(n):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=torch.tensor([ids + out], device=dev)).logits[0, -1]
        t = int(logits.argmax())
        if t == END:
            break
        out.append(t)
    model.train()
    return tk.decode(out)


def main():
    a = args()
    from tokenizers import Tokenizer
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train = np.memmap(os.path.join(DATA, "train.bin"), dtype=np.uint16, mode="r")
    valid = np.memmap(os.path.join(DATA, "valid.bin"), dtype=np.uint16, mode="r")
    tk = Tokenizer.from_file(os.path.join(HERE, "out", "tokenizer.json"))
    out = os.path.join(HERE, "out", a.name)
    os.makedirs(out, exist_ok=True)
    tok_per_step = a.batch * a.ctx
    total = a.steps or len(train) // tok_per_step
    eval_rng = np.random.default_rng(0)                 # same validation windows every time
    eval_idx = [eval_rng.integers(0, len(valid) - a.ctx - 1, a.batch) for _ in range(a.eval_batches)]

    model = make_model(a).to(dev)
    describe(model, a)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=True)
    step, best = 0, float("inf")
    ck = os.path.join(out, "ckpt.pt")
    if a.resume and os.path.exists(ck):
        s = torch.load(ck, map_location=dev)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        step, best = s["step"], s["best"]
        rng = np.random.default_rng(a.seed + step)
        print(f"resumed at step {step}, best validation loss {best:.4f}")
    run = torch.compile(model) if a.compile else model
    print(f"{total} steps x {tok_per_step} tokens = {total * tok_per_step / 1e6:.0f}M tokens "
          f"({total * tok_per_step / len(train):.2f} passes over SODA)")

    log = open(os.path.join(out, "log.txt"), "a")
    t0, acc, nacc, t_last, last_tps = time.time(), 0.0, 0, time.time(), 0.0
    while step < total:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a, total)
        x, y = get_batch(train, rng.integers(0, len(train) - a.ctx - 1, a.batch), a, dev)
        loss = loss_of(run, x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        acc += loss.item() if step % 10 == 0 or step == total else 0.0
        nacc += 1 if step % 10 == 0 or step == total else 0

        if step % 100 == 0 or step == total:
            dt = time.time() - t_last
            t_last = time.time()
            tps = 100 * tok_per_step / dt if step % 100 == 0 else 0
            last_tps = tps or last_tps
            eta = (total - step) * tok_per_step / tps / 60 if tps else 0
            line = (f"step {step}/{total}  loss {acc / max(1, nacc):.3f}  lr {lr_at(step, a, total):.2e}  "
                    f"{tps / 1e3:.0f}K tok/s  {(time.time() - t0) / 60:.1f} min, ~{eta:.0f} min left")
            print(line)
            log.write(line + "\n"); log.flush()
            acc, nacc = 0.0, 0

        if step % a.eval_every == 0 or step == total:
            v = evaluate(run, valid, eval_idx, a, dev)
            line = f"  validation loss {v:.3f}  sample: {sample(model, tk, dev)!r}"
            if v < best:
                best = v
                model.save_pretrained(os.path.join(out, "hf"))
                line += "  (best, saved)"
            print(line)
            log.write(line + "\n"); log.flush()
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                        "best": best, "args": vars(a)}, ck)
    print(f"done: best validation loss {best:.3f}, model in {os.path.join(out, 'hf')}")
    if last_tps:
        full = len(train) // tok_per_step * tok_per_step
        print(f"at {last_tps / 1e3:.0f}K tokens/s, one pass over SODA takes ~{full / last_tps / 60:.0f} min")


if __name__ == "__main__":
    main()
