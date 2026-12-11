#!/usr/bin/env python3
"""
export_tok.py - the GPT-2 BPE tokenizer (used by TinyStories / GPT-Neo) for the 486.

  python export_tok.py out_3M out_8M

Writes to each folder given:
  MERGES.BIN   the 50000 merge rules as token ids, sorted by pair for binary search,
               then the token of each of the 256 bytes (bpe.h reads it)
  TOKTEST.BIN  test strings with the Hugging Face tokenizer's ids (toktest checks them):
               hand-written edge cases, then the first 500 stories of TinyStories-valid
"""
import os
import struct
import sys

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

TOK = "EleutherAI/gpt-neo-125M"          # as on the TinyStories model cards

EDGE = [
    "Once upon a time, there was a little girl named Lily.",
    "Lily's dog didn't want to go. She'll say \"I'm sorry\" and they've gone, he'd said.",
    "SHE'LL DON'T 'sun 'ss ' re ''", "Hello\n\nWorld", "Hello \n\n World  ", "  two spaces",
    "trailing  ", "\ttab\there", "a\r\nb", "x\n", "\n", " ", "   ", "a  b   c    d",
    "123 4567 89a b12 3.14 1,000,000", "!!! ... ?! (hi) [x] {y} #tag @me $5 100% a&b",
    "--- ** ~~ << >> == !=", "mixed CASE Words AND numbers 42X", "e-mail co-op re-enter",
    "\"quoted\" 'single' `back`", "end.", "a", "Z", "0", "'", "''", "'s", "'S", "'ll've",
    "café naïve été", "“Smart quotes” and ‘apostrophes’ — dash…",
    "½ cup, x²", "你好 world", "emoji \U0001F600 ok",
]


def byte_encoder():
    """GPT-2's fixed map: byte -> the printable character that stands for it in the vocab."""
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


def main():
    outs = sys.argv[1:] or ["out_8M"]
    tok = AutoTokenizer.from_pretrained(TOK)
    vocab = tok.get_vocab()

    lines = open(hf_hub_download(TOK, "merges.txt"), encoding="utf-8").read().split("\n")
    merges = [l.split(" ") for l in lines if l and not l.startswith("#version")]
    rows = []
    for rank, (a, b) in enumerate(merges):
        ia, ib, ir = vocab[a], vocab[b], vocab[a + b]
        assert max(ia, ib, ir) < 65536 and rank < 65536
        rows.append((ia << 16 | ib, rank, ir))
    rows.sort()
    be = byte_encoder()
    byte_tok = [vocab[be[b]] for b in range(256)]

    path = hf_hub_download("roneneldan/TinyStories", "TinyStories-valid.txt", repo_type="dataset")
    stories = open(path, encoding="utf-8").read().split("<|endoftext|>")[:500]
    cases = EDGE + stories
    n_ascii = sum(all(ord(ch) < 128 for ch in s) for s in cases)

    for out in outs:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "MERGES.BIN"), "wb") as f:
            f.write(b"BPE1" + struct.pack("<I", len(rows)))
            for k, r, i in rows:
                f.write(struct.pack("<IHH", k, r, i))
            f.write(struct.pack("<256H", *byte_tok))
        with open(os.path.join(out, "TOKTEST.BIN"), "wb") as f:
            f.write(struct.pack("<I", len(cases)))
            for s in cases:
                b = s.encode("utf-8")
                ids = tok.encode(s, add_special_tokens=False)
                f.write(struct.pack("<I", len(b)) + b + struct.pack(f"<I{len(ids)}I", len(ids), *ids))
    print(f"{len(rows)} merges, {len(cases)} test strings ({n_ascii} pure ASCII, "
          f"{sum(len(s.encode()) for s in cases) / 1e3:.0f} KB) -> {', '.join(outs)}")


if __name__ == "__main__":
    main()
