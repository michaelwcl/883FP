#!/usr/bin/env python3
"""
export.py - the trained chat model -> the 486's files (TinyStories' format, so chatrun runs it).

  python export.py                         out/base/hf -> out/base/486/       (fp16, step 1)
  python export.py --int8                  out/base/hf -> out/base_q8/486/    (int8, step 2)
  python export.py --eval                  ... and the validation loss of exactly those weights
  python export.py --int8 --keep 0,7 --rank 32 --eval
                                           step 3: keep layers 0 and 7, every matrix as a
                                           rank-32 product B A (from its SVD), int8 factors
                                           -> out/base_L2r32/486/  (--tag to name it)
  python export.py --name base --prompt "Hi! How are you today?" --steps 32

Writes to out/<name>/486/:
  MODEL.BIN    header + weights, matrices as [out][in] rows: fp16, or with --int8 every
               matrix as int8 with one fp32 scale per row (symmetric: scale = max|row| / 127),
               vectors and position embeddings still fp16. With --rank R (file version 2)
               each matrix W is two factors A [R][in], B [out][R] from W's SVD
               (B = U sqrt(S), A = sqrt(S) V^T), stored A then B
  PROMPT.BIN   one user turn: <|user|> prompt <|bot|>
  EXPECT.BIN   PyTorch reference: greedy tokens + logits of the first step, fp32 math
               with the same fp16-rounded weights, so chatrun must match it exactly
and copies VOCAB.BIN, MERGES.BIN, TOKTEST.BIN from out/ (prep.py).
"""
import argparse
import os
import shutil
import struct

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EOT, USER, BOT, END = 0, 1, 2, 3
MATS = ("attn_w", "proj_w", "fc_w", "fcproj_w")      # per layer; plus wte


def quantize(w):
    """symmetric int8 per row: returns (q int8, scale fp32 per row)"""
    w = np.asarray(w, dtype=np.float32)
    s = np.abs(w).max(axis=1) / 127.0
    s[s == 0] = 1.0
    q = np.clip(np.rint(w / s[:, None]), -127, 127).astype(np.int8)
    return q, s.astype(np.float32)


def write_model(path, cfg, p, mats, dtype, rank):
    """p: fp32 arrays (fp16-rounded) for vectors / position table; mats: matrix key ->
    list of packs in file order (one, or A then B when low rank); a pack is
    ("q8", q, scale) or ("f16", array)"""
    with open(path, "wb") as f:
        f.write(b"GPTN")
        # version (2 = low rank), dims, dtype (1 fp16, 2 int8), local window, local-layer bits[, rank]
        head = [2 if rank else 1, cfg["n_layer"], cfg["n_head"], cfg["n_embd"], cfg["vocab"],
                cfg["n_ctx"], dtype, cfg["window"], cfg["local_mask"]] + ([rank] if rank else [])
        f.write(struct.pack(f"<{len(head)}I", *head))

        def w(k):
            for pk in mats.get(k, [("f16", p.get(k))]):
                if pk[0] == "q8":
                    f.write(pk[2].astype("<f4").tobytes() + pk[1].tobytes())
                else:
                    f.write(np.ascontiguousarray(pk[1], dtype=np.float32).astype("<f2").tobytes())
        w("wte"); w("wpe")
        for l in range(cfg["n_layer"]):
            for k in ("ln1_w", "ln1_b", "attn_w", "proj_w", "proj_b",
                      "ln2_w", "ln2_b", "fc_w", "fc_b", "fcproj_w", "fcproj_b"):
                w(f"h{l}.{k}")
        w("lnf_w"); w("lnf_b")


def pack(w, int8):
    """one stored matrix -> (pack, the exact fp32 values the 486 computes with)"""
    if int8:
        q, s = quantize(w)
        return ("q8", q, s), q.astype(np.float32) * s[:, None]
    h = np.asarray(w, dtype=np.float32).astype(np.float16).astype(np.float32)
    return ("f16", h), h


def store(w, int8, rank):
    """matrix -> (packs in file order, effective fp32 matrix)"""
    if not rank:
        pk, eff = pack(w, int8)
        return [pk], eff
    u, sv, vt = np.linalg.svd(np.asarray(w, dtype=np.float64), full_matrices=False)
    r = np.sqrt(sv[:rank])
    pa, a = pack((r[:, None] * vt[:rank]).astype(np.float32), int8)     # A [R][in]
    pb, b = pack((u[:, :rank] * r).astype(np.float32), int8)            # B [out][R]
    return [pa, pb], (b.astype(np.float64) @ a.astype(np.float64)).astype(np.float32)


def cut_layers(model, keep):
    """a new model with only the listed layers (in order), weights copied"""
    from transformers import GPTNeoConfig, GPTNeoForCausalLM
    d = model.config.to_dict()
    d.pop("attention_layers", None)
    d["num_layers"] = len(keep)
    d["attention_types"] = [[[model.config.attention_layers[k]], 1] for k in keep]
    new = GPTNeoForCausalLM(GPTNeoConfig.from_dict(d)).eval()
    old = model.state_dict()
    sd = {}
    for k, v in old.items():
        if k.startswith("transformer.h."):
            l = int(k.split(".")[2])
            if l in keep:
                sd[k.replace(f"transformer.h.{l}.", f"transformer.h.{keep.index(l)}.", 1)] = v
        else:
            sd[k] = v
    new.load_state_dict(sd)
    return new


def val_loss(model, batches=40, batch=64):
    """validation loss of the model as given (fp32 math), on train.py's fixed windows"""
    import torch
    import torch.nn.functional as F
    data = np.memmap(os.path.join(HERE, "..", "..", "data", "soda", "valid.bin"), dtype=np.uint16, mode="r")
    ctx = model.config.max_position_embeddings
    rng = np.random.default_rng(0)
    model = model.to("cuda")
    tot = 0.0
    with torch.no_grad():
        for _ in range(batches):
            idx = rng.integers(0, len(data) - ctx - 1, batch)
            x = torch.from_numpy(np.stack([data[i:i + ctx + 1] for i in idx]).astype(np.int64)).cuda()
            lg = model(input_ids=x[:, :-1]).logits
            tot += F.cross_entropy(lg.view(-1, lg.size(-1)), x[:, 1:].reshape(-1)).item()
    model.to("cpu")
    return tot / batches


def main():
    import torch
    from tokenizers import Tokenizer
    from transformers import GPTNeoForCausalLM

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="base")
    ap.add_argument("--prompt", default="Hi! How are you today?")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--int8", action="store_true", help="int8 matrices (step 2)")
    ap.add_argument("--eval", action="store_true", help="also measure the validation loss (GPU)")
    ap.add_argument("--keep", default="", help="layers to keep, e.g. 0,7 (step 3)")
    ap.add_argument("--rank", type=int, default=0, help="rank of every matrix (step 3)")
    ap.add_argument("--tag", default="", help="output name (default from the options)")
    a = ap.parse_args()
    src = os.path.join(HERE, "out", a.name, "hf")
    keep = [int(k) for k in a.keep.split(",")] if a.keep else None
    tag = a.tag or (a.name + (f"_L{len(keep)}" if keep else "") + (f"_r{a.rank}" if a.rank and not keep else f"r{a.rank}" if a.rank else "")
                    + ("_q8" if a.int8 and not (keep or a.rank) else ""))
    out = os.path.join(HERE, "out", tag, "486")
    os.makedirs(out, exist_ok=True)

    tk = Tokenizer.from_file(os.path.join(HERE, "out", "tokenizer.json"))
    model = GPTNeoForCausalLM.from_pretrained(src, torch_dtype=torch.float32).eval()
    c = model.config
    C = c.hidden_size
    if keep:
        model = cut_layers(model, keep)
        c = model.config
    # every matrix: full or low rank, fp16 or int8; the model gets the exact values the 486 uses
    sd32 = {k: v.numpy().copy() for k, v in model.state_dict().items()}
    mats, eff = {}, {}
    mats["wte"], eff["transformer.wte.weight"] = store(sd32["transformer.wte.weight"], a.int8, a.rank)
    for l in range(c.num_layers):
        at = f"transformer.h.{l}.attn.attention."
        m = f"transformer.h.{l}.mlp."
        mats[f"h{l}.attn_w"], qkv = store(np.concatenate([sd32[at + "q_proj.weight"], sd32[at + "k_proj.weight"],
                                                           sd32[at + "v_proj.weight"]]), a.int8, a.rank)
        for j, k in enumerate(("q_proj", "k_proj", "v_proj")):
            eff[at + k + ".weight"] = qkv[j * C:(j + 1) * C]
        mats[f"h{l}.proj_w"], eff[at + "out_proj.weight"] = store(sd32[at + "out_proj.weight"], a.int8, a.rank)
        mats[f"h{l}.fc_w"], eff[m + "c_fc.weight"] = store(sd32[m + "c_fc.weight"], a.int8, a.rank)
        mats[f"h{l}.fcproj_w"], eff[m + "c_proj.weight"] = store(sd32[m + "c_proj.weight"], a.int8, a.rank)
    with torch.no_grad():                    # vectors: round to fp16, keep fp32 math
        for t in model.parameters():
            t.copy_(t.half().float())
        sdm = model.state_dict()
        for k, v in eff.items():
            sdm[k].copy_(torch.from_numpy(v))
    sd = {k: v.numpy() for k, v in model.state_dict().items()}

    problems = []                            # anything chatrun.c does not implement
    if c.activation_function != "gelu_new":
        problems.append(f"activation {c.activation_function}")
    if abs(c.layer_norm_epsilon - 1e-5) > 1e-12:
        problems.append(f"layernorm eps {c.layer_norm_epsilon}")
    if c.intermediate_size not in (None, 4 * C):
        problems.append(f"MLP width {c.intermediate_size}")
    if not torch.equal(model.lm_head.weight, model.transformer.wte.weight):
        problems.append("output layer not tied to the token embedding")
    if any(k.endswith(("q_proj.bias", "k_proj.bias", "v_proj.bias")) for k in sd):
        problems.append("q/k/v have a bias")
    if c.num_layers > 32 or set(c.attention_layers) - {"global", "local"}:
        problems.append(f"attention layers {c.attention_layers}")
    if problems:
        raise SystemExit("model differs from what chatrun.c implements: " + "; ".join(problems))

    mask = sum(1 << l for l, kind in enumerate(c.attention_layers) if kind == "local")
    cfg = dict(n_layer=c.num_layers, n_head=c.num_heads, n_embd=C, vocab=c.vocab_size,
               n_ctx=c.max_position_embeddings, window=c.window_size, local_mask=mask)
    p = {"wte": sd["transformer.wte.weight"], "wpe": sd["transformer.wpe.weight"],
         "lnf_w": sd["transformer.ln_f.weight"], "lnf_b": sd["transformer.ln_f.bias"]}
    for l in range(c.num_layers):
        h = f"transformer.h.{l}."
        at = h + "attn.attention."
        p[f"h{l}.ln1_w"] = sd[h + "ln_1.weight"]; p[f"h{l}.ln1_b"] = sd[h + "ln_1.bias"]
        p[f"h{l}.attn_w"] = np.concatenate([sd[at + "q_proj.weight"], sd[at + "k_proj.weight"],
                                            sd[at + "v_proj.weight"]])
        p[f"h{l}.proj_w"] = sd[at + "out_proj.weight"]; p[f"h{l}.proj_b"] = sd[at + "out_proj.bias"]
        p[f"h{l}.ln2_w"] = sd[h + "ln_2.weight"]; p[f"h{l}.ln2_b"] = sd[h + "ln_2.bias"]
        p[f"h{l}.fc_w"] = sd[h + "mlp.c_fc.weight"]; p[f"h{l}.fc_b"] = sd[h + "mlp.c_fc.bias"]
        p[f"h{l}.fcproj_w"] = sd[h + "mlp.c_proj.weight"]; p[f"h{l}.fcproj_b"] = sd[h + "mlp.c_proj.bias"]
    write_model(os.path.join(out, "MODEL.BIN"), cfg, p, mats, 2 if a.int8 else 1, a.rank)
    for f in ("VOCAB.BIN", "MERGES.BIN", "TOKTEST.BIN"):
        shutil.copy(os.path.join(HERE, "out", f), out)

    ids = [USER] + tk.encode(" " + a.prompt, add_special_tokens=False).ids + [BOT]
    with open(os.path.join(out, "PROMPT.BIN"), "wb") as f:
        f.write(struct.pack("<I", len(ids)) + struct.pack(f"<{len(ids)}I", *ids))

    # greedy reference, token by token with the KV cache (as chatrun), not stopping at <|end|>
    gen, logits0, past = [], None, None
    x = torch.tensor([ids])
    with torch.no_grad():
        for s in range(a.steps):
            o = model(x, past_key_values=past, use_cache=True)
            past = o.past_key_values
            lg = o.logits[0, -1]
            if s == 0:
                logits0 = lg.numpy()
            gen.append(int(lg.argmax()))
            x = torch.tensor([[gen[-1]]])
    with open(os.path.join(out, "EXPECT.BIN"), "wb") as f:
        f.write(struct.pack("<II", len(gen), len(logits0)))
        f.write(struct.pack(f"<{len(gen)}I", *gen))
        f.write(np.asarray(logits0, dtype="<f4").tobytes())

    size = os.path.getsize(os.path.join(out, "MODEL.BIN"))
    macs = sum(sum(pk[1].size for pk in v) for k, v in mats.items() if k != "wte") + \
        (sum(pk[1].size for pk in mats["wte"]) if a.rank else c.vocab_size * C)
    print(f"{tag} ({'int8' if a.int8 else 'fp16'}{f', rank {a.rank}' if a.rank else ''}"
          f"{f', layers {keep} kept' if keep else ''}): ~{macs / 1e6:.2f}M multiply-adds/token")
    print(f"  {c.num_layers} layers, {C} wide, {c.num_heads} heads, vocab {c.vocab_size}, "
          f"context {c.max_position_embeddings}; MODEL.BIN {size / 1e6:.1f} MB -> {out}")
    print(f"prompt {ids}")
    print(f"reference: {tk.decode(ids + gen, skip_special_tokens=False)!r}")
    if a.eval:
        print(f"validation loss with these weights: {val_loss(model):.4f}")


if __name__ == "__main__":
    main()
