#!/usr/bin/env python3
"""
prep.py - SODA dialogues -> tokenizer + token files for the chat model.

  python prep.py              (downloads ~860 MB once; then about 10-20 min)

1. SODA (allenai/soda, CC-BY-4.0): keeps two-person dialogues with alternating
   turns, first speaker = user, ending on a bot turn. One dialogue becomes
     <|user|> Hi!<|bot|> Hello, how are you?<|end|><|user|> ...<|end|><|endoftext|>
   (each turn's text gets one leading space, as GPT-2 style tokenizers expect)
2. trains a 4096-token byte-level BPE on the turn texts of 300K training
   dialogues. GPT-2's splitting rules, so bpe.h runs it unchanged on the 486.
   Ids 0-3 are <|endoftext|> <|user|> <|bot|> <|end|>.        -> out/tokenizer.json
3. tokenizes every dialogue           -> ../../data/soda/{train,valid}.bin (uint16)
4. the 486's files                    -> out/VOCAB.BIN, out/MERGES.BIN, out/TOKTEST.BIN
"""
import json
import os
import struct
import time

import numpy as np

SPECIALS = ["<|endoftext|>", "<|user|>", "<|bot|>", "<|end|>"]
EOT, USER, BOT, END = 0, 1, 2, 3
VOCAB = 4096
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "soda")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

# typographic punctuation -> ASCII (the 486 prints ASCII; keeps the vocab for words)
ASCII = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                       "–": "-", "—": "-", "…": "...", " ": " "})

EDGE = [
    "Hi! How are you today?", "I'm fine, thanks. You?", "Don't worry, it'll be OK.",
    "  two spaces", "trailing  ", "a\nb", "123 4567 3.14 $5 100%", "!!! ... ?! (hi)",
    "SHE'LL DON'T 'sun", "e-mail co-op", "\"quoted\" 'single'", "'", "a", " ",
]


def bytes_to_unicode():
    """GPT-2's map: byte -> the printable character that stands for it in the vocab."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def dialogues(split):
    """yields each usable dialogue as a list of turn texts (user, bot, user, bot, ...)"""
    from datasets import load_dataset
    ds = load_dataset("allenai/soda", split=split)
    kept = skipped = 0
    for row in ds:
        turns, spk = row["dialogue"], row["speakers"]
        if len(turns) < 2 or len(set(spk)) != 2 or any(a == b for a, b in zip(spk, spk[1:])):
            skipped += 1
            continue
        turns = [" ".join(t.translate(ASCII).split()) for t in turns]
        if len(turns) % 2:
            turns = turns[:-1]                      # end on the bot's turn
        if any(not t or not t.isascii() for t in turns):
            skipped += 1
            continue
        kept += 1
        yield turns
    print(f"  {split}: kept {kept} dialogues, skipped {skipped}")


def train_tokenizer(n_dialogues=300_000):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tk.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=SPECIALS, show_progress=True,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())

    def texts():
        for i, d in enumerate(dialogues("train")):
            if i >= n_dialogues:
                break
            for t in d:
                yield " " + t
    tk.train_from_iterator(texts(), trainer=tr)
    for i, s in enumerate(SPECIALS):
        assert tk.token_to_id(s) == i, s
    assert tk.get_vocab_size() == VOCAB, tk.get_vocab_size()
    tk.save(os.path.join(OUT, "tokenizer.json"))
    return tk


def encode_split(tk, split, path):
    """all dialogues of a split -> one uint16 token stream"""
    n_tok = n_dlg = 0
    batch = []
    with open(path, "wb") as f:
        def flush():
            nonlocal n_tok
            enc = tk.encode_batch([" " + t for d in batch for t in d], add_special_tokens=False)
            out, k = [], 0
            for d in batch:
                for j in range(len(d)):
                    out.append(USER if j % 2 == 0 else BOT)
                    out.extend(enc[k].ids)
                    k += 1
                    if j % 2:
                        out.append(END)
                out.append(EOT)
            np.asarray(out, dtype=np.uint16).tofile(f)
            n_tok += len(out)
        for d in dialogues(split):
            batch.append(d)
            n_dlg += 1
            if len(batch) == 20000:
                flush()
                batch = []
        if batch:
            flush()
    print(f"  {split}: {n_dlg} dialogues, {n_tok / 1e6:.1f}M tokens ({n_tok / n_dlg:.0f} per dialogue)")


def write_486_files(tk):
    m = json.loads(tk.to_str())["model"]
    vocab = m["vocab"]
    rows = []
    for rank, mg in enumerate(m["merges"]):
        a, b = mg.split(" ") if isinstance(mg, str) else mg
        rows.append((vocab[a] << 16 | vocab[b], rank, vocab[a + b]))
    rows.sort()
    be = bytes_to_unicode()
    with open(os.path.join(OUT, "MERGES.BIN"), "wb") as f:
        f.write(b"BPE1" + struct.pack("<I", len(rows)))
        for k, r, i in rows:
            f.write(struct.pack("<IHH", k, r, i))
        f.write(struct.pack("<256H", *[vocab[be[b]] for b in range(256)]))

    bd = {c: b for b, c in be.items()}
    inv = {i: s for s, i in vocab.items()}
    with open(os.path.join(OUT, "VOCAB.BIN"), "wb") as f:
        f.write(struct.pack("<I", VOCAB))
        for i in range(VOCAB):
            t = SPECIALS[i].encode() if i < len(SPECIALS) else bytes(bd[ch] for ch in inv[i])
            f.write(struct.pack("<H", len(t)) + t)

    cases = list(EDGE)
    for i, d in enumerate(dialogues("validation")):
        if i >= 300:
            break
        cases += [" " + t for t in d]
    with open(os.path.join(OUT, "TOKTEST.BIN"), "wb") as f:
        f.write(struct.pack("<I", len(cases)))
        for s in cases:
            b = s.encode()
            ids = tk.encode(s, add_special_tokens=False).ids
            f.write(struct.pack("<I", len(b)) + b + struct.pack(f"<I{len(ids)}I", len(ids), *ids))
    print(f"  486 files: {len(rows)} merges, {len(cases)} tokenizer test strings")


def main():
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    print("training the tokenizer")
    tk = train_tokenizer()
    for s in ["Hi! How are you today?", "I'm so happy you came to my birthday party."]:
        print(f"  {s!r} -> {tk.encode(' ' + s).tokens}")
    print("tokenizing")
    encode_split(tk, "train", os.path.join(DATA, "train.bin"))
    encode_split(tk, "validation", os.path.join(DATA, "valid.bin"))
    write_486_files(tk)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
