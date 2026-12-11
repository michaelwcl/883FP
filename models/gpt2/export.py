#!/usr/bin/env python3
"""
export.py - GPT-2 small for the 486: weights stored as fp16 (default) or 4-bit, math in fp32.

Writes to out/ (or --out):
  GPT2.BIN    model (header + weights, matrices as [out][in] rows)
  VOCAB.BIN   token -> bytes, for printing output
  PROMPT.BIN  the prompt's token ids
  EXPECT.BIN  PyTorch reference: greedy token ids + logits of the first generated step

The reference runs PyTorch in fp32 with the SAME rounded weights (fp16, or the
dequantized 4-bit values), so the C engine must reproduce its greedy tokens exactly
(logits to ~1e-4).

--q4: every matrix (wte, wpe, the 4 per layer) is 4-bit, symmetric, one fp16 scale
per --group weights along each row. wte's --keep columns stay fp16: they meet the
final hidden state's outlier dimensions (up to ~200x the median) in the output
head, and quantizing them breaks the model (wikitext-2 ppl 34 -> 800).

--fit (GPT2.BIN v2 + EMB.BIN): the 4-bit model trimmed to fit in the 486's RAM. Layers
in --drop are left out; the output head keeps only the --vocab most frequent tokens
(ranked on --rank text) plus a row -> token id table; group sizes differ for the layers,
the head and the embeddings; positions are cut to --ctx. The input embedding stays the
full vocabulary, in EMB.BIN (one row per token, read from disk, so it takes no RAM).
The reference has no KV cache: it recomputes the whole sequence each step.

Usage: python export.py [--model gpt2] [--prompt "..."] [--steps 16]
       python export.py --q4 --out out_q4
       python export.py --fit --out out_fit      (defaults: 16K vocab, drop layer 1, groups 128/32/32)
"""
import argparse
import os
import struct

import numpy as np

MAGIC = b"GPT2"


def gpt2_byte_decoder():
    """GPT-2's fixed byte <-> printable-character map (from the original encoder.py),
    inverted: character -> byte."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("\u00a1"), ord("\u00ac") + 1))
          + list(range(ord("\u00ae"), ord("\u00ff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


MATS = ("attn_w", "proj_w", "fc_w", "fcproj_w")        # the 4 matrices of each layer


def q4_rows(w, g):
    """4-bit quantize a float32 [rows][in] matrix, groups of g along each row.
    Returns (bytes, dequantized float32 copy). Each row is stored as in/g fp16 scales,
    then in/2 bytes of nibbles (low nibble = even column); value = (nibble - 8) * scale."""
    r, k = w.shape
    x = np.ascontiguousarray(w, dtype=np.float32).reshape(r, k // g, g)   # w may be a .T view
    s = np.abs(x).max(-1, keepdims=True) / np.float32(7)
    s = np.where(s > 0, s, np.float32(1)).astype(np.float16).astype(np.float32)
    q = np.clip(np.rint(x / s), -8, 7)
    deq = (q * s).reshape(r, k).astype(np.float32)          # exact: 4-bit int x fp16 scale
    nib = (q + 8).astype(np.uint8).reshape(r, k)
    packed = nib[:, 0::2] | (nib[:, 1::2] << 4)
    rows = np.concatenate([s.reshape(r, k // g).astype("<f2").view(np.uint8), packed], axis=1)
    return rows.tobytes(), deq


def quantize(p, cfg, g, cols):
    """Replace p's matrices with their dequantized 4-bit values (for the reference) and
    return what write_model needs for dtype 2."""
    q = dict(g=g, cols=list(cols), mats={})
    W = p["wte"]
    W2 = W.copy(); W2[:, cols] = 0                     # kept columns don't set the scales
    q["mats"]["wte"], deq = q4_rows(W2, g)
    deq[:, cols] = W[:, cols]
    q["keep"] = W[:, cols]                             # [vocab][K], stored fp16
    p["wte"] = deq
    q["mats"]["wpe"], p["wpe"] = q4_rows(p["wpe"], g)
    for l in range(cfg["n_layer"]):
        for k in MATS:
            q["mats"][f"h{l}.{k}"], p[f"h{l}.{k}"] = q4_rows(p[f"h{l}.{k}"], g)
    return q


def write_model(path, cfg, p, q=None):
    """cfg: n_layer n_head n_embd vocab n_ctx; p: dict of float32 numpy arrays
    (matrices already [out][in]). q: None for fp16 (dtype 1), or quantize()'s result
    for 4-bit (dtype 2: header + group, K, K column ids; wte's kept columns follow wte)."""
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<7I", 1, cfg["n_layer"], cfg["n_head"], cfg["n_embd"],
                            cfg["vocab"], cfg["n_ctx"], 1 if q is None else 2))  # version, ..., dtype
        if q is not None:
            f.write(struct.pack(f"<2I{len(q['cols'])}I", q["g"], len(q["cols"]), *q["cols"]))

        def w(a):
            f.write(np.ascontiguousarray(a, dtype=np.float32).astype("<f2").tobytes())

        def m(name):                                   # a matrix: fp16 or 4-bit rows
            f.write(q["mats"][name]) if q is not None else w(p[name])
        m("wte")
        if q is not None:
            w(q["keep"])
        m("wpe")
        for l in range(cfg["n_layer"]):
            for k in ("ln1_w", "ln1_b", "attn_w", "attn_b", "proj_w", "proj_b",
                      "ln2_w", "ln2_b", "fc_w", "fc_b", "fcproj_w", "fcproj_b"):
                m(f"h{l}.{k}") if k in MATS else w(p[f"h{l}.{k}"])
        w(p["lnf_w"]); w(p["lnf_b"])


def rank_vocab(how, V):
    """token ids, most frequent first (ties by id): wikitext-2 train, SODA dialogues, or both (mix)"""
    import itertools
    from datasets import load_dataset
    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2")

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
    return np.lexsort((np.arange(V), -c))


def fit_quantize(p, cfg, gl, gh, ge, cols, ids, ctx, kept):
    """--fit: like quantize(), with a trimmed head (rows = ids), layers `kept` only, separate
    group sizes, positions cut to ctx. Replaces p's entries with the dequantized values the
    reference uses (p["emb"] = input embedding, p["head"] = output head rows)."""
    W = p["wte"]
    W2 = W.copy(); W2[:, cols] = 0                     # kept columns don't set the scales
    q = dict(gl=gl, gh=gh, ge=ge, cols=list(cols), ids=[int(i) for i in ids], ctx=ctx, kept=list(kept), mats={})
    q["head"], hd = q4_rows(W2[ids], gh)
    hd[:, cols] = W[ids][:, cols]
    q["hkeep"] = W[ids][:, cols]
    erows, ed = q4_rows(W2, ge)
    ed[:, cols] = W[:, cols]
    q["emb"] = np.concatenate([np.frombuffer(erows, np.uint8).reshape(len(W), -1),
                               np.ascontiguousarray(W[:, cols]).astype("<f2").view(np.uint8)], axis=1).tobytes()
    p["emb"], p["head"] = ed, hd
    q["wpe"], p["wpe"] = q4_rows(p["wpe"][:ctx], ge)
    for l in kept:
        for k in MATS:
            q["mats"][f"h{l}.{k}"], p[f"h{l}.{k}"] = q4_rows(p[f"h{l}.{k}"], gl)
    return q


def write_fit(path, emb_path, cfg, p, q):
    """GPT2.BIN v2: header (version 2, kept layers, heads, width, full vocab, positions, dtype 2,
    head rows, group sizes layers/head/embeddings, K), K column ids, head row -> token ids,
    then the head (4-bit rows + fp16 kept columns), wpe, the kept layers, ln_f.
    EMB.BIN: per token, its 4-bit row (group ge) then its K fp16 kept columns."""
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<12I", 2, len(q["kept"]), cfg["n_head"], cfg["n_embd"], cfg["vocab"],
                            q["ctx"], 2, len(q["ids"]), q["gl"], q["gh"], q["ge"], len(q["cols"])))
        f.write(struct.pack(f"<{len(q['cols'])}I", *q["cols"]))
        f.write(struct.pack(f"<{len(q['ids'])}I", *q["ids"]))

        def w(a):
            f.write(np.ascontiguousarray(a, dtype=np.float32).astype("<f2").tobytes())
        f.write(q["head"]); w(q["hkeep"]); f.write(q["wpe"])
        for l in q["kept"]:
            for k in ("ln1_w", "ln1_b", "attn_w", "attn_b", "proj_w", "proj_b",
                      "ln2_w", "ln2_b", "fc_w", "fc_b", "fcproj_w", "fcproj_b"):
                f.write(q["mats"][f"h{l}.{k}"]) if k in MATS else w(p[f"h{l}.{k}"])
        w(p["lnf_w"]); w(p["lnf_b"])
    with open(emb_path, "wb") as f:
        f.write(q["emb"])


def write_vocab(path, toks):
    """toks: list of bytes objects, one per token id."""
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(toks)))
        for t in toks:
            f.write(struct.pack("<H", len(t)) + t)


def write_prompt(path, ids):
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(ids)) + struct.pack(f"<{len(ids)}I", *ids))


def write_expect(path, gen_ids, logits0):
    with open(path, "wb") as f:
        f.write(struct.pack("<II", len(gen_ids), len(logits0)))
        f.write(struct.pack(f"<{len(gen_ids)}I", *gen_ids))
        f.write(np.asarray(logits0, dtype="<f4").tobytes())


def main():
    import torch
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--prompt", default="Hello, my name is")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--out", default="out")
    ap.add_argument("--q4", action="store_true", help="4-bit weights (dtype 2)")
    ap.add_argument("--group", type=int, default=32, help="4-bit: weights per fp16 scale")
    ap.add_argument("--keep", default="496,430,36,314,374,442,6,703",
                    help="4-bit: wte columns kept fp16 (GPT-2 small's largest final-state dims)")
    ap.add_argument("--fit", action="store_true", help="trimmed 4-bit model, GPT2.BIN v2 + EMB.BIN")
    ap.add_argument("--vocab", type=int, default=16384, help="fit: tokens kept in the output head")
    ap.add_argument("--rank", choices=["wiki", "soda", "mix"], default="mix", help="fit: ranking text")
    ap.add_argument("--drop", default="1", help="fit: layers left out, e.g. 1 or 1,3")
    ap.add_argument("--g-layers", type=int, default=128)
    ap.add_argument("--g-head", type=int, default=32)
    ap.add_argument("--g-emb", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=128, help="fit: positions kept (prompt + steps must fit)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    tok = GPT2Tokenizer.from_pretrained(a.model)
    model = GPT2LMHeadModel.from_pretrained(a.model).float().eval()
    with torch.no_grad():                    # round every weight to fp16, keep fp32 math
        for t in model.parameters():
            t.copy_(t.half().float())
    c = model.config
    cfg = dict(n_layer=c.n_layer, n_head=c.n_head, n_embd=c.n_embd, vocab=c.vocab_size,
               n_ctx=c.n_positions)

    sd = {k: v.numpy() for k, v in model.state_dict().items()}
    p = {"wte": sd["transformer.wte.weight"], "wpe": sd["transformer.wpe.weight"],
         "lnf_w": sd["transformer.ln_f.weight"], "lnf_b": sd["transformer.ln_f.bias"]}
    for l in range(c.n_layer):
        h = f"transformer.h.{l}."
        # HF GPT-2 uses Conv1D: weight is [in][out]; store [out][in] rows
        p[f"h{l}.ln1_w"] = sd[h + "ln_1.weight"]; p[f"h{l}.ln1_b"] = sd[h + "ln_1.bias"]
        p[f"h{l}.attn_w"] = sd[h + "attn.c_attn.weight"].T; p[f"h{l}.attn_b"] = sd[h + "attn.c_attn.bias"]
        p[f"h{l}.proj_w"] = sd[h + "attn.c_proj.weight"].T; p[f"h{l}.proj_b"] = sd[h + "attn.c_proj.bias"]
        p[f"h{l}.ln2_w"] = sd[h + "ln_2.weight"]; p[f"h{l}.ln2_b"] = sd[h + "ln_2.bias"]
        p[f"h{l}.fc_w"] = sd[h + "mlp.c_fc.weight"].T; p[f"h{l}.fc_b"] = sd[h + "mlp.c_fc.bias"]
        p[f"h{l}.fcproj_w"] = sd[h + "mlp.c_proj.weight"].T; p[f"h{l}.fcproj_b"] = sd[h + "mlp.c_proj.bias"]
    if a.fit:
        return export_fit(a, tok, model, c, cfg, p)
    q = None
    if a.q4:
        assert model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr(), "wte not tied"
        q = quantize(p, cfg, a.group, [int(s) for s in a.keep.split(",") if s])
        with torch.no_grad():                # the reference runs on the dequantized weights
            T = lambda name: torch.from_numpy(np.ascontiguousarray(p[name]))
            model.transformer.wte.weight.copy_(T("wte"))           # also the tied output head
            model.transformer.wpe.weight.copy_(T("wpe"))
            for l, blk in enumerate(model.transformer.h):          # Conv1D stores [in][out]
                blk.attn.c_attn.weight.copy_(T(f"h{l}.attn_w").T)
                blk.attn.c_proj.weight.copy_(T(f"h{l}.proj_w").T)
                blk.mlp.c_fc.weight.copy_(T(f"h{l}.fc_w").T)
                blk.mlp.c_proj.weight.copy_(T(f"h{l}.fcproj_w").T)
    write_model(os.path.join(a.out, "GPT2.BIN"), cfg, p, q)

    # exact bytes of each token (GPT-2's byte-level BPE maps bytes to printable chars)
    bd = gpt2_byte_decoder()
    write_vocab(os.path.join(a.out, "VOCAB.BIN"),
                [bytes(bd[ch] for ch in tok.convert_ids_to_tokens(i))
                 for i in range(c.vocab_size)])
    ids = tok.encode(a.prompt)
    write_prompt(os.path.join(a.out, "PROMPT.BIN"), ids)

    # greedy reference, token by token with the KV cache (same as the C engine)
    gen, logits0, past = [], None, None
    x = torch.tensor([ids])
    with torch.no_grad():
        for s in range(a.steps):
            o = model(x, past_key_values=past, use_cache=True)
            past = o.past_key_values
            lg = o.logits[0, -1]
            if s == 0:
                logits0 = lg.numpy()
            nxt = int(lg.argmax())
            gen.append(nxt)
            x = torch.tensor([[nxt]])
    write_expect(os.path.join(a.out, "EXPECT.BIN"), gen, logits0)

    size = os.path.getsize(os.path.join(a.out, "GPT2.BIN"))
    fmt = f"4-bit g{a.group}, wte columns {q['cols']} fp16" if q else "fp16"
    print(f"model {a.model}: {c.n_layer} layers, {c.n_embd} wide, vocab {c.vocab_size}; "
          f"{fmt}; GPT2.BIN {size / 1e6:.1f} MB ({size / 2**20:.1f} MiB)")
    print(f"prompt {ids}")
    print(f"reference: {a.prompt!r} ->{tok.decode(gen)!r}")


def export_fit(a, tok, model, c, cfg, p):
    import torch
    cols = [int(s) for s in a.keep.split(",") if s]
    drop = {int(s) for s in a.drop.split(",") if s}
    kept = [l for l in range(c.n_layer) if l not in drop]
    V = c.vocab_size
    ids = rank_vocab(a.rank, V)[:a.vocab].copy()
    if a.vocab < V and 50256 not in ids:
        ids[-1] = 50256                                # always keep end-of-text
    ids = np.sort(ids)                                 # head rows in token order
    q = fit_quantize(p, cfg, a.g_layers, a.g_head, a.g_emb, cols, ids, a.ctx, kept)
    write_fit(os.path.join(a.out, "GPT2.BIN"), os.path.join(a.out, "EMB.BIN"), cfg, p, q)

    with torch.no_grad():                    # reference model: dequantized weights, kept layers
        T = lambda name: torch.from_numpy(np.ascontiguousarray(p[name]))
        model.transformer.wte.weight.copy_(T("emb"))
        model.transformer.wpe.weight[:a.ctx].copy_(T("wpe"))
        for l, blk in enumerate(model.transformer.h):
            if l in kept:
                blk.attn.c_attn.weight.copy_(T(f"h{l}.attn_w").T)
                blk.attn.c_proj.weight.copy_(T(f"h{l}.proj_w").T)
                blk.mlp.c_fc.weight.copy_(T(f"h{l}.fc_w").T)
                blk.mlp.c_proj.weight.copy_(T(f"h{l}.fcproj_w").T)
        model.transformer.h = torch.nn.ModuleList([model.transformer.h[l] for l in kept])
        head = T("head")

    bd = gpt2_byte_decoder()
    write_vocab(os.path.join(a.out, "VOCAB.BIN"),
                [bytes(bd[ch] for ch in tok.convert_ids_to_tokens(i)) for i in range(V)])
    pids = tok.encode(a.prompt)
    if len(pids) + a.steps > a.ctx:
        raise SystemExit(f"prompt + steps = {len(pids) + a.steps} > --ctx {a.ctx}")
    write_prompt(os.path.join(a.out, "PROMPT.BIN"), pids)

    seq, gen, logits0 = list(pids), [], None   # greedy, whole sequence each step (no KV cache)
    with torch.no_grad():
        for s in range(a.steps):
            h = model.transformer(torch.tensor([seq]), use_cache=False).last_hidden_state[0, -1]
            lg = head @ h
            if s == 0:
                logits0 = lg.numpy()
            nxt = int(ids[int(lg.argmax())])
            gen.append(nxt); seq.append(nxt)
    write_expect(os.path.join(a.out, "EXPECT.BIN"), gen, logits0)

    size = os.path.getsize(os.path.join(a.out, "GPT2.BIN"))
    esize = os.path.getsize(os.path.join(a.out, "EMB.BIN"))
    print(f"fit: layers {kept} ({len(kept)} of {c.n_layer}), head {len(ids)} tokens ({a.rank}), groups "
          f"{a.g_layers}/{a.g_head}/{a.g_emb}, {a.ctx} positions; GPT2.BIN {size / 2**20:.1f} MiB (in RAM), "
          f"EMB.BIN {esize / 2**20:.1f} MiB (on disk)")
    print(f"prompt {pids}")
    print(f"reference: {a.prompt!r} ->{tok.decode(gen)!r}")


if __name__ == "__main__":
    main()
