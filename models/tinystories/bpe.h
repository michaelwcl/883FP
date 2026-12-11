/*
 * bpe.h - GPT-2 byte-level BPE encoder (the tokenizer TinyStories / GPT-Neo use).
 *
 * Text -> token ids in two steps, as in GPT-2's encoder.py:
 *   1. split into pieces with GPT-2's pattern
 *        's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
 *      (\p{L}, \p{N}, \s for non-ASCII characters are approximated by code point
 *      ranges; ASCII is exact)
 *   2. per piece: one token per byte, then repeatedly merge the adjacent pair
 *      with the lowest merge rank (all its occurrences, left to right)
 * The merge rules come from MERGES.BIN (export_tok.py), as token ids sorted
 * by pair so a lookup is a binary search.
 *
 * Header-only: include it in exactly one .c file.
 */
#ifndef BPE_H
#define BPE_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static uint32_t *bpe_key;          /* a << 16 | b, sorted */
static uint16_t *bpe_rank, *bpe_res;
static int bpe_n, bpe_byte[256];   /* token of each single byte */

/* MERGES.BIN: "BPE1", u32 n, n x (u32 key, u16 rank, u16 result), 256 x u16 byte tokens */
static int bpe_load(const char *fn)
{
    FILE *f = fopen(fn, "rb");
    char magic[4];
    uint32_t n, i;
    uint16_t rr[2], bt[256];
    if (!f) return 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "BPE1", 4) || fread(&n, 4, 1, f) != 1) {
        fclose(f); return 0;
    }
    bpe_key = malloc(n * 4); bpe_rank = malloc(n * 2); bpe_res = malloc(n * 2);
    for (i = 0; i < n; i++)
        if (fread(&bpe_key[i], 4, 1, f) != 1 || fread(rr, 2, 2, f) != 2) { fclose(f); return 0; }
        else { bpe_rank[i] = rr[0]; bpe_res[i] = rr[1]; }
    if (fread(bt, 2, 256, f) != 256) { fclose(f); return 0; }
    for (i = 0; i < 256; i++)
        bpe_byte[i] = bt[i];
    fclose(f);
    bpe_n = n;
    return 1;
}

/* rank of merging tokens a, b (-1: no such rule); *res = the merged token */
static int bpe_find(int a, int b, int *res)
{
    uint32_t k = (uint32_t)a << 16 | b;
    int lo = 0, hi = bpe_n - 1, m;
    while (lo <= hi) {
        m = (lo + hi) / 2;
        if (bpe_key[m] < k) lo = m + 1;
        else if (bpe_key[m] > k) hi = m - 1;
        else { *res = bpe_res[m]; return bpe_rank[m]; }
    }
    return -1;
}

/* BPE on one piece of n bytes; writes the tokens to w, returns how many */
static int bpe_piece(const unsigned char *s, int n, int *w)
{
    int len = n, i, j, best, br, r, res, a, b, mres = 0;
    for (i = 0; i < n; i++)
        w[i] = bpe_byte[s[i]];
    for (;;) {
        best = -1; br = 1 << 30;
        for (i = 0; i + 1 < len; i++)
            if ((r = bpe_find(w[i], w[i + 1], &res)) >= 0 && r < br) { br = r; best = i; mres = res; }
        if (best < 0)
            break;
        a = w[best]; b = w[best + 1];
        for (i = j = 0; i < len; )             /* merge every (a, b), left to right */
            if (i + 1 < len && w[i] == a && w[i + 1] == b) { w[j++] = mres; i += 2; }
            else w[j++] = w[i++];
        len = j;
    }
    return len;
}

/* character classes: L letter, N number, S whitespace, O other */
static int bpe_class(int cp)
{
    if (cp < 0x80) {
        if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return 'L';
        if (cp >= '0' && cp <= '9') return 'N';
        if (cp == ' ' || (cp >= 9 && cp <= 13)) return 'S';
        return 'O';
    }
    if (cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
        cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000) return 'S';
    if (cp == 0xB2 || cp == 0xB3 || cp == 0xB9 || (cp >= 0xBC && cp <= 0xBE)) return 'N';
    if (cp == 0xAA || cp == 0xB5 || cp == 0xBA || (cp >= 0xC0 && cp <= 0x2FF && cp != 0xD7 && cp != 0xF7))
        return 'L';
    if ((cp >= 0x370 && cp <= 0x3FF && cp != 0x375 && cp != 0x37E && cp != 0x384 && cp != 0x385 &&
         cp != 0x387) || (cp >= 0x400 && cp <= 0x52F && (cp < 0x482 || cp > 0x489)) ||
        (cp >= 0x3041 && cp <= 0x30FF && cp != 0x30A0 && cp != 0x30FB) ||
        (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0xAC00 && cp <= 0xD7A3))
        return 'L';
    return 'O';
}

/* class of the character at s[i] (UTF-8); *len = its length in bytes */
static int bpe_cls_at(const unsigned char *s, int n, int i, int *len)
{
    int b = s[i], k = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1, cp, j;
    if (b < 0x80 || i + k > n) { *len = 1; return b < 0x80 ? bpe_class(b) : 'O'; }
    cp = b & (0x3F >> (k - 1));
    for (j = 1; j < k; j++)
        cp = cp << 6 | (s[i + j] & 0x3F);
    *len = k;
    return bpe_class(cp);
}

/* end of the run of class c starting at i (i itself must be of class c) */
static int bpe_run(const unsigned char *s, int n, int i, int c)
{
    int len;
    while (i < n && bpe_cls_at(s, n, i, &len) == c)
        i += len;
    return i;
}

/* length of the piece starting at i */
static int bpe_split(const unsigned char *s, int n, int i)
{
    static const char *const con[] = { "s", "t", "re", "ve", "m", "ll", "d" };
    int k, j, c, len, e;
    if (s[i] == '\'')                                         /* 's 't 're 've 'm 'll 'd */
        for (k = 0; k < 7; k++) {
            int l = strlen(con[k]);
            if (i + 1 + l <= n && !memcmp(s + i + 1, con[k], l))
                return l + 1;
        }
    j = i + (s[i] == ' ' && i + 1 < n);                       /* optional leading space */
    c = bpe_cls_at(s, n, j, &len);
    if (j > i && c == 'S')
        c = 'S', j = i;                                       /* space then space: no prefix */
    if (c == 'L' || c == 'N' || c == 'O')                     /*  ?\p{L}+  ?\p{N}+  ?[^\s\p{L}\p{N}]+ */
        return bpe_run(s, n, j, c) - i;
    e = bpe_run(s, n, i, 'S');                                /* \s+(?!\S) | \s+ */
    if (e < n) {                                              /* leave the last one for the next word */
        int last = i, p = i;
        while (p < e) { last = p; bpe_cls_at(s, n, p, &len); p += len; }
        if (last > i)
            return last - i;
    }
    return e - i;
}

/* text -> tokens; returns the count (at most max) */
static int bpe_encode(const char *text, int n, int *out, int max)
{
    const unsigned char *s = (const unsigned char *)text;
    int i = 0, m = 0, l, k, *w = malloc(n * sizeof(int) + 4);
    while (i < n) {
        l = bpe_split(s, n, i);
        k = bpe_piece(s + i, l, w);
        if (m + k > max) k = max - m;
        memcpy(out + m, w, k * sizeof(int));
        m += k;
        i += l;
    }
    free(w);
    return m;
}

#endif
