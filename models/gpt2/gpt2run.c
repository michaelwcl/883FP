/*
 * gpt2run.c - GPT-2 inference for the 486: fp16 or 4-bit weights, fp32 math.
 *
 * Straightforward loops (no optimization): the weights are mmap'd from GPT2.BIN
 * and paged in from disk by the kernel as each layer needs them; fp16 -> fp32
 * goes through an exact 64K-entry lookup table. KV cache, greedy decoding.
 *
 * GPT2.BIN v1 dtype 1: fp16 matrices. v1 dtype 2: 4-bit matrices, each row stored
 * as (in/G) fp16 scales then in/2 bytes of nibbles (low nibble = even column),
 * value = (nibble - 8) * scale; wte's K outlier columns are kept as a separate
 * fp16 [V][K] table (zero in the 4-bit wte) and added back.
 * v2 (dtype 2, "fit"): dropped layers are simply absent; the output head holds only
 * VH of the V tokens (a row -> token id table maps them back); group sizes differ for
 * the layers (GL), the head (GH) and the embeddings (GE); the input embedding is the
 * full vocabulary in EMB.BIN, read with pread() one row per token, so it takes no RAM.
 * After setup the whole process is mlockall()ed so the weights can never be evicted
 * (-n skips this: weights then page in from disk as in the baseline).
 * 4-bit kernel (default): the multiplies are precomputed. For each block of up to 32
 * inputs, a table holds every input times each of the 16 weight levels (2 KB, so it stays
 * in the 8 KB L1 cache), and every row of the matrix then only looks up and adds; the
 * sums run in the same order as the plain kernel (-s), so the results match it.
 * The prompt (PROMPT.BIN token ids) and the check against PyTorch (EXPECT.BIN)
 * come from export.py.
 *
 * Usage: ./gpt2run [-p "prompt"] [steps] [-v] [-n] [-s]   (default: as many steps as EXPECT.BIN holds)
 *   -p TEXT  your own prompt, tokenized here (bpe.h, GPT-2's tokenizer; needs MERGES.BIN from
 *            tinystories/export_tok.py, which is GPT-2's too); no PyTorch check, and prompt +
 *            steps must fit the model's positions (128 for the --fit export)
 *   -t TEMP  sample instead of always taking the most likely token (greedy, the default, is
 *            what the PyTorch check compares; GPT-2 small loops under greedy): softmax at
 *            temperature TEMP over the -k K most likely tokens (default 40, at most 64);
 *            -r SEED repeats a run (default: seeded from the clock, printed). With -p or -t,
 *            generation stops at end-of-text.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <errno.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include "bpe.h"

typedef uint16_t f16;

static int L, NH, C, V, NCTX, HS;           /* layers, heads, width, vocab, positions, head size */
static int DT, K;                            /* dtype (1 fp16, 2 4-bit), kept wte columns */
static int VH, GL, GH, GE;                   /* head rows; group sizes: layers, head, embeddings */
static const uint32_t *kcol, *hmap;          /* the K kept columns; head row -> token (NULL = same) */
static size_t model_len;
static float lut[65536];                     /* fp16 bit pattern -> float */
static const float q4v[16] = { -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7 };

typedef struct {                             /* matrices: f16 rows (dtype 1) or 4-bit rows (dtype 2) */
    const f16 *ln1_w, *ln1_b, *attn_b, *proj_b, *ln2_w, *ln2_b, *fc_b, *fcproj_b;
    const void *attn_w, *proj_w, *fc_w, *fcproj_w;
} Layer;
static const void *head, *wpe;               /* head: [VH] rows (v1: wte, also the input embedding) */
static const f16 *hkeep, *lnf_w, *lnf_b;     /* hkeep: [VH][K] fp16 kept columns of the head */
static int emb_fd = -1;                      /* v2: EMB.BIN, rows of rowbytes(C, GE) + 2K bytes */
static char *ebuf;
static Layer *lay;

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static double cputime(void)
{
    struct timespec t;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* exact IEEE half -> single conversion, used once to fill the table */
static float half_to_float(uint16_t h)
{
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF, u;
    float f;
    if (e == 0) {                                   /* zero / subnormal: m * 2^-24 */
        f = ldexpf((float)m, -24);
        return s ? -f : f;
    }
    if (e == 31)
        u = (s << 31) | 0x7F800000 | (m << 13);     /* inf / nan */
    else
        u = (s << 31) | ((e + 112) << 23) | (m << 13);
    memcpy(&f, &u, 4);
    return f;
}

static void *map_file(const char *fn, size_t *len)
{
    int fd = open(fn, O_RDONLY);
    struct stat st;
    void *p;
    if (fd < 0 || fstat(fd, &st) < 0) { fprintf(stderr, "ERROR: cannot open %s\n", fn); exit(1); }
    p = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { perror("mmap"); exit(1); }
    *len = st.st_size;
    return p;
}

/* bytes of one stored row of a matrix with nin inputs, group size g */
static size_t rowbytes(int nin, int g)
{
    return DT == 1 ? (size_t)nin * 2 : (size_t)(nin / g) * 2 + nin / 2;
}

static const char *P;                        /* walks the file */
static const f16 *take_vec(size_t n) { const f16 *r = (const f16 *)P; P += n * 2; return r; }
static const void *take_mat(size_t rows, int nin, int g) { const void *r = P; P += rows * rowbytes(nin, g); return r; }

static void check_group(int g, int nin)
{
    if (g < 2 || g % 2 || nin % g) { fprintf(stderr, "ERROR: bad group size %d\n", g); exit(1); }
}

static void load_model(const char *fn)
{
    size_t len, need;
    const uint32_t *h = map_file(fn, &len);
    int l;

    if (memcmp(h, "GPT2", 4) || h[1] < 1 || h[1] > 2 || (h[7] != 1 && h[7] != 2) || (h[1] == 2 && h[7] != 2)) {
        fprintf(stderr, "ERROR: %s is not a GPT2 v1 (fp16/4-bit) or v2 model\n", fn); exit(1);
    }
    L = h[2]; NH = h[3]; C = h[4]; V = h[5]; NCTX = h[6]; DT = h[7]; HS = C / NH;
    VH = V; GL = GH = GE = 2; K = 0;
    P = (const char *)(h + 8);
    if (h[1] == 1 && DT == 2) {                         /* v1 4-bit: one group size */
        GL = GH = GE = h[8]; K = h[9]; kcol = h + 10;
        P = (const char *)(h + 10 + K);
    } else if (h[1] == 2) {
        VH = h[8]; GL = h[9]; GH = h[10]; GE = h[11]; K = h[12]; kcol = h + 13; hmap = h + 13 + K;
        P = (const char *)(h + 13 + K + VH);
    }
    if (DT == 2) { check_group(GL, C); check_group(GH, C); check_group(GE, C); }
    head = take_mat(VH, C, GH);
    if (DT == 2) hkeep = take_vec((size_t)VH * K);
    wpe = take_mat(NCTX, C, GE);
    lay = calloc(L, sizeof(Layer));
    for (l = 0; l < L; l++) {
        Layer *y = &lay[l];
        y->ln1_w = take_vec(C);                 y->ln1_b = take_vec(C);
        y->attn_w = take_mat(3 * C, C, GL);     y->attn_b = take_vec(3 * C);
        y->proj_w = take_mat(C, C, GL);         y->proj_b = take_vec(C);
        y->ln2_w = take_vec(C);                 y->ln2_b = take_vec(C);
        y->fc_w = take_mat(4 * C, C, GL);       y->fc_b = take_vec(4 * C);
        y->fcproj_w = take_mat(C, 4 * C, GL);   y->fcproj_b = take_vec(C);
    }
    lnf_w = take_vec(C);
    lnf_b = take_vec(C);
    need = P - (const char *)h;
    if (need != len) { fprintf(stderr, "ERROR: %s is %zu bytes, expected %zu\n", fn, len, need); exit(1); }
    model_len = len;
    if (h[1] == 2) {                                    /* full-vocabulary input embedding */
        struct stat st;
        size_t rb = rowbytes(C, GE) + (size_t)K * 2;
        emb_fd = open("EMB.BIN", O_RDONLY);
        if (emb_fd < 0 || fstat(emb_fd, &st) < 0 || (size_t)st.st_size != (size_t)V * rb) {
            fprintf(stderr, "ERROR: EMB.BIN missing or not %zu bytes\n", (size_t)V * rb); exit(1);
        }
        ebuf = malloc(rb);
    }
}

/* ------------------------------------------------------------------ kernels */
static void layernorm(float *out, const float *x, const f16 *w, const f16 *b)
{
    float m = 0.0f, v = 0.0f, d, r;
    int i;
    for (i = 0; i < C; i++) m += x[i];
    m /= C;
    for (i = 0; i < C; i++) { d = x[i] - m; v += d * d; }
    v /= C;
    r = 1.0f / sqrtf(v + 1e-5f);
    for (i = 0; i < C; i++)
        out[i] = (x[i] - m) * r * lut[w[i]] + lut[b[i]];
}

/* out[o] = b[o] + sum_i W[o][i] * x[i] */
static void matvec_f16(float *out, const float *x, const f16 *W, const f16 *b, int nout, int nin)
{
    int o, i;
    for (o = 0; o < nout; o++) {
        const f16 *w = W + (size_t)o * nin;
        float s = b ? lut[b[o]] : 0.0f;
        for (i = 0; i < nin; i++)
            s += lut[w[i]] * x[i];
        out[o] = s;
    }
}

/* same with 4-bit rows: each group's dot product is scaled once */
static void matvec_q4(float *out, const float *x, const char *W, const f16 *b, int nout, int nin, int G)
{
    size_t rb = rowbytes(nin, G);
    int o, g, i, ng = nin / G;
    for (o = 0; o < nout; o++) {
        const f16 *sc = (const f16 *)(W + (size_t)o * rb);
        const unsigned char *q = (const unsigned char *)(sc + ng);
        float s = b ? lut[b[o]] : 0.0f;
        for (g = 0; g < ng; g++) {
            const float *xx = x + g * G;
            float d = 0.0f;
            for (i = 0; i < G / 2; i++, q++)
                d += q4v[*q & 15] * xx[2 * i] + q4v[*q >> 4] * xx[2 * i + 1];
            s += d * lut[sc[g]];
        }
        out[o] = s;
    }
}

/* precomputed multiplies: tab[i][n] = level n * x[j + i] for one block of inputs; all rows
   of the matrix walk that block, then the next block. acc[o] = row o's sum for the group so
   far, added (scaled) into out[o] once per group, in the same order as matvec_q4. */
#define QB 32                                /* inputs per table block: 32 x 16 floats = 2 KB */
static float *tab, *acc;
static int slow;                             /* -s: plain kernel */

static void matvec_q4t(float *out, const float *x, const char *W, const f16 *b, int nout, int nin, int G)
{
    size_t rb = rowbytes(nin, G);
    int o, g, j, i, n, ng = nin / G, bs = (G <= QB || G % QB) ? G : QB;
    for (o = 0; o < nout; o++) out[o] = b ? lut[b[o]] : 0.0f;
    for (g = 0; g < ng; g++) {
        for (o = 0; o < nout; o++) acc[o] = 0.0f;
        for (j = g * G; j < (g + 1) * G; j += bs) {
            for (i = 0; i < bs; i++)
                for (n = 0; n < 16; n++) tab[i * 16 + n] = q4v[n] * x[j + i];
            for (o = 0; o < nout; o++) {
                const unsigned char *q = (const unsigned char *)W + (size_t)o * rb + ng * 2 + j / 2;
                const float *t = tab;
                float d = acc[o];
                for (i = 0; i < bs; i += 2, q++, t += 32)
                    d += t[*q & 15] + t[16 + (*q >> 4)];
                acc[o] = d;
            }
        }
        for (o = 0; o < nout; o++)
            out[o] += acc[o] * lut[((const f16 *)(W + (size_t)o * rb))[g]];
    }
}

static void matvec(float *out, const float *x, const void *W, const f16 *b, int nout, int nin, int g)
{
    if (DT == 1)   matvec_f16(out, x, W, b, nout, nin);
    else if (slow) matvec_q4(out, x, W, b, nout, nin, g);
    else           matvec_q4t(out, x, W, b, nout, nin, g);
}

/* out = row r of a [rows][C] matrix (wte, wpe) with group size G, as floats */
static void get_row(float *out, const void *M, int r, int G)
{
    int i, g;
    if (DT == 1) {
        const f16 *w = (const f16 *)M + (size_t)r * C;
        for (i = 0; i < C; i++) out[i] = lut[w[i]];
        return;
    }
    {
        const f16 *sc = (const f16 *)((const char *)M + (size_t)r * rowbytes(C, G));
        const unsigned char *q = (const unsigned char *)(sc + C / G);
        for (g = 0; g < C / G; g++) {
            float s = lut[sc[g]];
            for (i = g * G; i < (g + 1) * G; i += 2, q++) {
                out[i] = q4v[*q & 15] * s;
                out[i + 1] = q4v[*q >> 4] * s;
            }
        }
    }
}

static float gelu(float x)                          /* GPT-2's tanh approximation */
{
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

/* --------------------------------------------------------------- forward */
static float *x, *xn, *qkv, *att, *hid, *kc, *vc, *logits;
static int TMAX;

/* one token at position pos; logits only if want_logits */
static void forward(int token, int pos, int want_logits)
{
    int l, h, t, i;
    if (emb_fd >= 0) {                                        /* v2: one row from EMB.BIN */
        size_t rb = rowbytes(C, GE);
        if (pread(emb_fd, ebuf, rb + K * 2, (off_t)token * (rb + K * 2)) != (ssize_t)(rb + K * 2)) {
            perror("EMB.BIN"); exit(1);
        }
        get_row(x, ebuf, 0, GE);
        for (i = 0; i < K; i++) x[kcol[i]] = lut[((const f16 *)(ebuf + rb))[i]];
    } else {
        get_row(x, head, token, GE);
        for (i = 0; i < K; i++)                               /* kept columns (4-bit: zero in wte) */
            x[kcol[i]] = lut[hkeep[(size_t)token * K + i]];
    }
    get_row(xn, wpe, pos, GE);
    for (i = 0; i < C; i++)
        x[i] += xn[i];

    for (l = 0; l < L; l++) {
        const Layer *y = &lay[l];
        float *K = kc + (size_t)l * TMAX * C, *Vv = vc + (size_t)l * TMAX * C;

        layernorm(xn, x, y->ln1_w, y->ln1_b);
        matvec(qkv, xn, y->attn_w, y->attn_b, 3 * C, C, GL);      /* q | k | v */
        memcpy(K + (size_t)pos * C, qkv + C, C * sizeof(float));
        memcpy(Vv + (size_t)pos * C, qkv + 2 * C, C * sizeof(float));

        for (h = 0; h < NH; h++) {                            /* causal attention */
            const float *q = qkv + h * HS;
            float *o = xn + h * HS, mx = -1e30f, sum = 0.0f, s;
            for (t = 0; t <= pos; t++) {
                const float *k = K + (size_t)t * C + h * HS;
                s = 0.0f;
                for (i = 0; i < HS; i++) s += q[i] * k[i];
                s /= sqrtf((float)HS);
                att[t] = s;
                if (s > mx) mx = s;
            }
            for (t = 0; t <= pos; t++) { att[t] = expf(att[t] - mx); sum += att[t]; }
            for (i = 0; i < HS; i++) o[i] = 0.0f;
            for (t = 0; t <= pos; t++) {
                const float *v = Vv + (size_t)t * C + h * HS;
                float a = att[t] / sum;
                for (i = 0; i < HS; i++) o[i] += a * v[i];
            }
        }
        matvec(qkv, xn, y->proj_w, y->proj_b, C, C, GL);          /* attn output -> qkv[0..C) */
        for (i = 0; i < C; i++) x[i] += qkv[i];

        layernorm(xn, x, y->ln2_w, y->ln2_b);
        matvec(hid, xn, y->fc_w, y->fc_b, 4 * C, C, GL);
        for (i = 0; i < 4 * C; i++) hid[i] = gelu(hid[i]);
        matvec(qkv, hid, y->fcproj_w, y->fcproj_b, C, 4 * C, GL);
        for (i = 0; i < C; i++) x[i] += qkv[i];
    }
    if (want_logits) {
        layernorm(xn, x, lnf_w, lnf_b);
        matvec(logits, xn, head, NULL, VH, C, GH);            /* (tied) output head */
        if (K) {
            int v, k;
            for (v = 0; v < VH; v++) {
                const f16 *w = hkeep + (size_t)v * K;
                float s = 0.0f;
                for (k = 0; k < K; k++) s += lut[w[k]] * xn[kcol[k]];
                logits[v] += s;
            }
        }
    }
}

/* ---------------------------------------------------------------- sampling */
static uint32_t rng = 1;

static float frand(void)                    /* xorshift32, uniform in [0, 1) */
{
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return (rng >> 8) * (1.0f / 16777216.0f);
}

/* pick a row of lg[0..n) from the softmax at temperature temp over the k largest */
static int sample(const float *lg, int n, float temp, int k)
{
    int idx[64], m = 0, i, j;
    float p[64], sum = 0.0f, r;
    for (i = 0; i < n; i++) {                       /* keep the k largest, sorted */
        if (m < k) j = m++;
        else if (lg[i] <= lg[idx[m - 1]]) continue;
        else j = m - 1;
        while (j > 0 && lg[idx[j - 1]] < lg[i]) { idx[j] = idx[j - 1]; j--; }
        idx[j] = i;
    }
    for (i = 0; i < m; i++) { p[i] = expf((lg[idx[i]] - lg[idx[0]]) / temp); sum += p[i]; }
    r = frand() * sum;
    for (i = 0; i < m - 1; i++) { r -= p[i]; if (r < 0.0f) break; }
    return idx[i];
}

/* ------------------------------------------------------------------ main */
static char **vocab;
static int *vlen;

static void load_vocab(const char *fn)
{
    FILE *f = fopen(fn, "rb");
    uint32_t n, i;
    uint16_t len;
    if (!f || fread(&n, 4, 1, f) != 1) { fprintf(stderr, "ERROR: %s\n", fn); exit(1); }
    vocab = calloc(n, sizeof(char *));
    vlen = calloc(n, sizeof(int));
    for (i = 0; i < n; i++) {
        if (fread(&len, 2, 1, f) != 1) { fprintf(stderr, "ERROR: %s truncated\n", fn); exit(1); }
        vocab[i] = malloc(len + 1);
        if (fread(vocab[i], 1, len, f) != len) { fprintf(stderr, "ERROR: %s truncated\n", fn); exit(1); }
        vlen[i] = len;
    }
    fclose(f);
}

static void put_token(int t)
{
    fwrite(vocab[t], 1, vlen[t], stdout);
    fflush(stdout);
}

int main(int argc, char **argv)
{
    FILE *f;
    uint32_t np, ne = 0, nl = 0, *prompt, *expect = NULL;
    float *exp_logits = NULL;
    int steps = -1, verbose = 0, lock = 1, a, i, s, tok, mism = 0;
    const char *text = NULL;
    float temp = 0.0f;
    int topk = 40, done = 0, seeded = 0;
    uint32_t seed = 0;
    double t0, c0, tt, tc, maxd = 0.0, ttot = 0.0, ctot = 0.0;

    for (a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "-v")) verbose = 1;
        else if (!strcmp(argv[a], "-n")) lock = 0;
        else if (!strcmp(argv[a], "-s")) slow = 1;
        else if (!strcmp(argv[a], "-p") && a + 1 < argc) text = argv[++a];
        else if (!strcmp(argv[a], "-t") && a + 1 < argc) temp = atof(argv[++a]);
        else if (!strcmp(argv[a], "-k") && a + 1 < argc) topk = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-r") && a + 1 < argc) { seed = strtoul(argv[++a], NULL, 10); seeded = 1; }
        else steps = atoi(argv[a]);
    }
    for (i = 0; i < 65536; i++)
        lut[i] = half_to_float(i);

    load_model("GPT2.BIN");
    load_vocab("VOCAB.BIN");
    if (DT == 1) printf("gpt2run - GPT-2, fp16 weights, fp32 math\n");
    else printf("gpt2run - GPT-2, 4-bit weights (groups: layers %d, head %d, embeddings %d; "
                "%d fp16 wte columns), fp32 math\n", GL, GH, GE, K);
    printf("[dbg] %d layers, %d heads, width %d, vocab %d (output head %d), GPT2.BIN %.1f MiB%s\n",
           L, NH, C, V, VH, model_len / 1048576.0, emb_fd >= 0 ? " + EMB.BIN on disk" : "");
    if (DT == 2) printf("[dbg] kernel: %s\n", slow ? "plain (-s)" : "precomputed multiplies");

    if (text) {                                 /* typed prompt: tokenize it here */
        int n = strlen(text), *ids = malloc((n + 1) * sizeof(int));
        if (!bpe_load("MERGES.BIN")) { fprintf(stderr, "ERROR: MERGES.BIN (copy it from tinystories)\n"); return 1; }
        np = bpe_encode(text, n, ids, n + 1);
        if (np == 0) { fprintf(stderr, "ERROR: empty prompt\n"); return 1; }
        prompt = malloc(np * 4);
        printf("[dbg] prompt tokens:");
        for (i = 0; i < (int)np; i++) {
            if (ids[i] < 0 || ids[i] >= V) { fprintf(stderr, "ERROR: token %d outside the vocabulary\n", ids[i]); return 1; }
            prompt[i] = ids[i];
            printf(" %d", ids[i]);
        }
        printf("\n");
        free(ids);
    } else {
        f = fopen("PROMPT.BIN", "rb");
        if (!f || fread(&np, 4, 1, f) != 1) { fprintf(stderr, "ERROR: PROMPT.BIN\n"); return 1; }
        prompt = malloc(np * 4);
        if (fread(prompt, 4, np, f) != np) { fprintf(stderr, "ERROR: PROMPT.BIN\n"); return 1; }
        fclose(f);
    }

    f = text ? NULL : fopen("EXPECT.BIN", "rb");     /* the reference is for PROMPT.BIN only */
    if (f && fread(&ne, 4, 1, f) == 1 && fread(&nl, 4, 1, f) == 1) {
        expect = malloc(ne * 4);
        exp_logits = malloc(nl * 4);
        if (fread(expect, 4, ne, f) != ne || fread(exp_logits, 4, nl, f) != nl) {
            fprintf(stderr, "ERROR: EXPECT.BIN truncated\n"); return 1;
        }
        fclose(f);
    }
    if (steps < 0) steps = ne ? (int)ne : 16;

    TMAX = np + steps;
    if (TMAX > NCTX) { fprintf(stderr, "ERROR: %d tokens > %d positions in GPT2.BIN\n", TMAX, NCTX); return 1; }
    x = malloc(C * 4); xn = malloc(C * 4); qkv = malloc(3 * C * 4); hid = malloc(4 * C * 4);
    att = malloc(TMAX * 4); logits = malloc(VH * 4);
    kc = calloc((size_t)L * TMAX * C, 4); vc = calloc((size_t)L * TMAX * C, 4);
    {
        int gmax = GL > GH ? GL : GH;
        if (GE > gmax) gmax = GE;
        if (QB > gmax) gmax = QB;
        tab = malloc((size_t)gmax * 16 * 4);
        acc = malloc((size_t)(VH > 4 * C ? VH : 4 * C) * 4);
    }
    if (!x || !xn || !qkv || !hid || !att || !logits || !kc || !vc || !tab || !acc) { fprintf(stderr, "ERROR: OOM\n"); return 1; }
    if (lock) {                                       /* page everything in now and pin it */
        t0 = now();
        if (mlockall(MCL_CURRENT) == 0)
            printf("[dbg] locked in RAM: GPT2.BIN %.1f MiB + KV cache %.1f MiB (%.0f s to read in)\n",
                   model_len / 1048576.0, 2.0 * L * TMAX * C * 4 / 1048576.0, now() - t0);
        else
            printf("[dbg] mlockall failed (%s): weights will page from disk\n", strerror(errno));
    }

    if (temp > 0.0f) {
        if (topk < 1) topk = 1;
        if (topk > 64) topk = 64;
        if (topk > VH) topk = VH;
        if (!seeded) seed = (uint32_t)time(NULL) ^ ((uint32_t)getpid() << 16);
        rng = seed ? seed : 1;
        printf("[dbg] sampling: temperature %.2f, top-%d, seed %u (-r %u repeats this run)\n",
               temp, topk, seed, seed);
    }
    printf("[dbg] prompt %u tokens, %d steps, EXPECT.BIN %s\n\n", np, steps, text ? "not used (-p)" : ne ? "found" : "not found");
    for (i = 0; i < (int)np; i++)
        put_token(prompt[i]);

    /* prompt: all but the last token only fill the KV cache */
    for (i = 0; i + 1 < (int)np; i++) {
        t0 = now(); c0 = cputime();
        forward(prompt[i], i, 0);
        if (verbose)
            fprintf(stderr, "\n[dbg] prompt token %d: %.1fs (cpu %.1fs)\n", i, now() - t0, cputime() - c0);
    }
    tok = prompt[np - 1];
    for (s = 0; s < steps; s++) {
        int best = 0;
        t0 = now(); c0 = cputime();
        forward(tok, np - 1 + s, 1);
        if (temp > 0.0f)
            best = sample(logits, VH, temp, topk);
        else
            for (i = 1; i < VH; i++)
                if (logits[i] > logits[best]) best = i;
        tt = now() - t0; tc = cputime() - c0;
        ttot += tt; ctot += tc;
        if (s == 0 && exp_logits && (int)nl == VH)
            for (i = 0; i < VH; i++)
                if (fabs(logits[i] - exp_logits[i]) > maxd) maxd = fabs(logits[i] - exp_logits[i]);
        if (hmap) best = hmap[best];                   /* head row -> token id */
        if (expect && s < (int)ne && (int)expect[s] != best)
            mism++;
        done++;
        if ((text || temp > 0.0f) && best == 50256) break;    /* end-of-text */
        put_token(best);
        if (verbose)
            fprintf(stderr, "\n[dbg] step %d: token %d%s, %.1fs (cpu %.1fs)\n", s, best,
                    expect && s < (int)ne && (int)expect[s] != best ? " DIFFERS from PyTorch" : "", tt, tc);
        tok = best;
    }

    printf("\n\n=== results ===\n");
    if (ne && temp > 0.0f)
        printf("vs PyTorch:   first-step logits max |diff| %.2e (tokens not compared: sampling)\n", maxd);
    else if (ne)
        printf("vs PyTorch:   %d of %d tokens differ, first-step logits max |diff| %.2e\n",
               mism, steps < (int)ne ? steps : (int)ne, maxd);
    printf("wall time:    %.1f s/token (%d tokens)\n", ttot / done, done);
    printf("cpu time:     %.1f s/token (this process only)\n", ctot / done);
    return 0;
}
