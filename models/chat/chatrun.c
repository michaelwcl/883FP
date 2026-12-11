/*
 * chatrun.c - the chat model (models/chat) on the 486: fp16 or int8 weights, fp32 math.
 *
 * The TinyStories engine (models/tinystories/tsrun.c) with the chat format:
 * GPT-Neo architecture, all global attention, 4096-token vocabulary where
 * 0-3 are <|endoftext|> <|user|> <|bot|> <|end|>. Weights mmap'd from MODEL.BIN
 * and paged in by the kernel; KV cache, greedy decoding.
 * Weight formats (MODEL.BIN dtype): 1 = fp16, converted through an exact
 * 64K-entry table; 2 = int8 matrices with one fp32 scale per row
 * (y = scale * sum(q * x) + bias, q -> float through a 256-entry table),
 * vectors and position embeddings still fp16.
 * Low rank (MODEL.BIN version 2, rank R > 0): every matrix W [out][in] is stored
 * as two factors, A [R][in] then B [out][R], and y = B (A x) + bias. The token
 * embedding too: it is B A (row of B times A) on the way in and B (A x) as the
 * output layer.
 *
 * Usage: ./chatrun [-p "message"] [steps] [-v]
 *        ./chatrun -i      conversation: type a message, get a reply, repeat; the whole
 *                          conversation stays in the KV cache (256 tokens, then it
 *                          starts over); an empty line or Ctrl+D ends it
 *   -p TEXT  one user turn: <|user|> TEXT <|bot|>, tokenized here (bpe.h,
 *            MERGES.BIN); the reply stops at <|end|>. Without -p the prompt
 *            comes from PROMPT.BIN and the tokens are checked against EXPECT.BIN
 *   steps    tokens to generate (default: as many as EXPECT.BIN holds, else 64)
 * Live view: /data/bin/llmviz ./chatrun [steps]   (see viz/llmviz.c)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include "llmshm.h"
#include "bpe.h"

enum { EOT, USER, BOT, END };              /* special tokens */

typedef uint16_t f16;

static int L, NH, C, V, NCTX, HS;           /* layers, heads, width, vocab, positions, head size */
static int WIN;                              /* local attention window */
static uint32_t LOCAL;                       /* bit l set: layer l uses local attention */
static int DT;                               /* weight format: 1 fp16, 2 int8 */
static float lut[65536];                     /* fp16 bit pattern -> float */
static float lut8[256];                      /* int8 bit pattern -> float */

typedef struct {                             /* a weight matrix, [rows][cols] */
    const f16 *h;                            /* fp16, or */
    const unsigned char *q;                  /* int8 ... */
    const float *s;                          /* ... with one scale per row */
} Mat;

typedef struct {                             /* a linear map: a, or b * a when low rank */
    Mat a, b;
} Lin;

typedef struct {
    const f16 *ln1_w, *ln1_b, *proj_b, *ln2_w, *ln2_b, *fc_b, *fcproj_b;
    Lin attn_w, proj_w, fc_w, fcproj_w;      /* attn_w = q | k | v, no bias */
} Layer;
static int RANK;                             /* 0: full matrices */
static Lin wte;
static const f16 *wpe, *lnf_w, *lnf_b;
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

static const char *fp;                      /* next byte of MODEL.BIN */

static const f16 *vec(size_t n)              /* fp16 vector (or position table) */
{
    const f16 *v = (const f16 *)fp;
    fp += n * 2;
    return v;
}

static Mat mat(size_t rows, size_t cols)
{
    Mat m = { NULL, NULL, NULL };
    if (DT == 1) {
        m.h = (const f16 *)fp; fp += rows * cols * 2;
    } else {                                 /* scales, then the int8 rows */
        m.s = (const float *)fp; fp += rows * 4;
        m.q = (const unsigned char *)fp; fp += rows * cols;
    }
    return m;
}

static Lin lin(size_t rows, size_t cols)
{
    Lin w;
    if (RANK) {
        w.a = mat(RANK, cols);
        w.b = mat(rows, RANK);
    } else {
        w.a = mat(rows, cols);
        memset(&w.b, 0, sizeof w.b);
    }
    return w;
}

static void load_model(const char *fn)
{
    size_t len, need;
    const uint32_t *h = map_file(fn, &len);
    int l;

    if (memcmp(h, "GPTN", 4) || (h[1] != 1 && h[1] != 2) || (h[7] != 1 && h[7] != 2)) {
        fprintf(stderr, "ERROR: %s is not a GPT-Neo v1/v2 fp16/int8 model (re-run export.py)\n", fn); exit(1);
    }
    L = h[2]; NH = h[3]; C = h[4]; V = h[5]; NCTX = h[6]; DT = h[7]; WIN = h[8]; LOCAL = h[9]; HS = C / NH;
    RANK = h[1] == 2 ? (int)h[10] : 0;
    fp = (const char *)(h + (h[1] == 2 ? 11 : 10));
    wte = lin(V, C);
    wpe = vec((size_t)NCTX * C);
    lay = calloc(L, sizeof(Layer));
    for (l = 0; l < L; l++) {
        Layer *y = &lay[l];
        y->ln1_w = vec(C);               y->ln1_b = vec(C);
        y->attn_w = lin(3 * C, C);
        y->proj_w = lin(C, C);           y->proj_b = vec(C);
        y->ln2_w = vec(C);               y->ln2_b = vec(C);
        y->fc_w = lin(4 * C, C);         y->fc_b = vec(4 * C);
        y->fcproj_w = lin(C, 4 * C);     y->fcproj_b = vec(C);
    }
    lnf_w = vec(C);
    lnf_b = vec(C);
    need = fp - (const char *)h;
    if (need != len) { fprintf(stderr, "ERROR: %s is %zu bytes, expected %zu\n", fn, len, need); exit(1); }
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

/* out[o] = b[o] + sum_i W[row0 + o][i] * x[i] */
static void matvec(float *out, const float *x, const Mat *W, int row0, const f16 *b, int nout, int nin)
{
    int o, i;
    for (o = 0; o < nout; o++) {
        size_t r = row0 + o;
        float s;
        if (W->q) {                             /* int8: scale * sum(q * x) */
            const unsigned char *w = W->q + r * nin;
            s = 0.0f;
            for (i = 0; i < nin; i++)
                s += lut8[w[i]] * x[i];
            s *= W->s[r];
            if (b) s += lut[b[o]];
        } else {
            const f16 *w = W->h + r * nin;
            s = b ? lut[b[o]] : 0.0f;
            for (i = 0; i < nin; i++)
                s += lut[w[i]] * x[i];
        }
        out[o] = s;
    }
}

static float *lrt;                          /* A x, RANK values */

/* out = W x + b, W full or low rank */
static void linear(float *out, const float *x, const Lin *w, const f16 *b, int nout, int nin)
{
    if (RANK) {
        matvec(lrt, x, &w->a, 0, NULL, RANK, nin);
        matvec(out, lrt, &w->b, 0, b, nout, RANK);
    } else
        matvec(out, x, &w->a, 0, b, nout, nin);
}

static float mval(const Mat *m, size_t row, size_t col, size_t cols)   /* one weight */
{
    return m->q ? lut8[m->q[row * cols + col]] * m->s[row] : lut[m->h[row * cols + col]];
}

static float gelu(float x)                          /* "gelu_new": tanh approximation */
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
    LZ_STAGE(0);
    if (RANK) {                                 /* embedding = row of B times A */
        int j;
        for (j = 0; j < RANK; j++)
            lrt[j] = mval(&wte.b, token, j, RANK);
        for (i = 0; i < C; i++) {
            float e = 0.0f;
            for (j = 0; j < RANK; j++)
                e += lrt[j] * mval(&wte.a, j, i, C);
            x[i] = e + lut[wpe[(size_t)pos * C + i]];
        }
    } else
        for (i = 0; i < C; i++)
            x[i] = mval(&wte.a, token, i, C) + lut[wpe[(size_t)pos * C + i]];

    for (l = 0; l < L; l++) {
        const Layer *y = &lay[l];
        float *K = kc + (size_t)l * TMAX * C, *Vv = vc + (size_t)l * TMAX * C;
        int tf = (LOCAL >> l & 1) && pos >= WIN ? pos - WIN + 1 : 0;   /* first visible position */

        LZ_STAGE(1 + 2 * l);
        layernorm(xn, x, y->ln1_w, y->ln1_b);
        linear(qkv, xn, &y->attn_w, NULL, 3 * C, C);          /* q | k | v */
        memcpy(K + (size_t)pos * C, qkv + C, C * sizeof(float));
        memcpy(Vv + (size_t)pos * C, qkv + 2 * C, C * sizeof(float));

        for (h = 0; h < NH; h++) {                            /* causal attention */
            const float *q = qkv + h * HS;
            float *o = xn + h * HS, mx = -1e30f, sum = 0.0f, s;
            for (t = tf; t <= pos; t++) {
                const float *k = K + (size_t)t * C + h * HS;
                s = 0.0f;
                for (i = 0; i < HS; i++) s += q[i] * k[i];      /* GPT-Neo: no 1/sqrt(HS) */
                att[t] = s;
                if (s > mx) mx = s;
            }
            for (t = tf; t <= pos; t++) { att[t] = expf(att[t] - mx); sum += att[t]; }
            for (i = 0; i < HS; i++) o[i] = 0.0f;
            for (t = tf; t <= pos; t++) {
                const float *v = Vv + (size_t)t * C + h * HS;
                float a = att[t] / sum;
                for (i = 0; i < HS; i++) o[i] += a * v[i];
            }
        }
        linear(qkv, xn, &y->proj_w, y->proj_b, C, C);         /* attn output -> qkv[0..C) */
        for (i = 0; i < C; i++) x[i] += qkv[i];

        LZ_STAGE(2 + 2 * l);
        layernorm(xn, x, y->ln2_w, y->ln2_b);
        linear(hid, xn, &y->fc_w, y->fc_b, 4 * C, C);
        for (i = 0; i < 4 * C; i++) hid[i] = gelu(hid[i]);
        linear(qkv, hid, &y->fcproj_w, y->fcproj_b, C, 4 * C);
        for (i = 0; i < C; i++) x[i] += qkv[i];
    }
    if (want_logits) {
        LZ_STAGE(2 * L + 1);
        layernorm(xn, x, lnf_w, lnf_b);
        LZ_STAGE(2 * L + 2);
        if (RANK)                                             /* low rank: A x once */
            matvec(lrt, xn, &wte.a, 0, NULL, RANK, C);
        for (i = 0; i < V; i += 2048) {                       /* tied output embedding, */
            int n = V - i < 2048 ? V - i : 2048;              /* in chunks for the progress */
            LZ_PROG((int)((long)i * 1000 / V));
            if (RANK)
                matvec(logits + i, lrt, &wte.b, i, NULL, n, RANK);
            else
                matvec(logits + i, xn, &wte.a, i, NULL, n, C);
        }
    }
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

static void put_token(int t, int generated)
{
    fwrite(vocab[t], 1, vlen[t], stdout);
    fflush(stdout);
    lz_text(vocab[t], vlen[t], generated);
}

/* ------------------------------------------------------------ conversation */
#define REPLY_MAX 64

static int argmax(void)
{
    int i, b = 0;
    for (i = 1; i < V; i++)
        if (logits[i] > logits[b]) b = i;
    return b;
}

/* -i: <|user|> message <|bot|> reply <|end|> <|user|> ... in one growing context */
static int chat(void)
{
    char line[512];
    int *ids = malloc((sizeof line + 8) * sizeof(int));
    int pos = 0, pend[2], npend = 0, turns = 0, n_read = 0, n_steps = 0, n_out = 0;
    int *uoff = malloc((sizeof line + 2) * sizeof(int)), *uend = malloc((sizeof line + 2) * sizeof(int));
    double c_read = 0.0, c_gen = 0.0;

    if (!bpe_load("MERGES.BIN")) { fprintf(stderr, "ERROR: MERGES.BIN\n"); return 1; }
    {   /* live view: named after the model folder, e.g. Chat-distill_L2r32 */
        char cwd[256], name[32];
        const char *b = getcwd(cwd, sizeof cwd) ? strrchr(cwd, '/') : NULL;
        snprintf(name, sizeof name, "Chat-%s", b ? b + 1 : "?");
        lz_init(name, "MODEL.BIN", L, 0, REPLY_MAX);
    }
    if (lz) { lz->chat = 1; lz->n_ctx = NCTX; }
    printf("\nConversation (context %d tokens). Empty line or Ctrl+D ends it.\n", NCTX);
    for (;;) {
        int n = 0, len, k, i, best, tok, got = 0, steps = 0, g0 = 0, g1 = 0;
        double c0, cr, cg = 0.0, dt;

        printf("\nyou> ");
        fflush(stdout);
        lz_hl(0, 0);
        lz_wait(1);
        if (!fgets(line, sizeof line - 1, stdin))
            break;
        lz_wait(0);
        len = strcspn(line, "\r\n");
        line[len] = 0;
        if (!len)
            break;

        /* to read: what the last reply left unread, <|user|> " "message <|bot|> */
        ids[0] = USER;
        memmove(line + 1, line, len + 1);
        line[0] = ' ';
        k = bpe_encode(line, len + 1, ids + 1, sizeof line);
        ids[k + 1] = BOT;
        n = k + 2;
        if (pos + npend + n + 8 > NCTX) {           /* no room for a reply: start over */
            printf("[context full: the conversation starts over]\n");
            pos = 0;
            npend = 0;
        }
        memmove(ids + npend, ids, n * sizeof(int));
        for (i = 0; i < npend; i++)
            ids[i] = pend[i];
        n += npend;
        npend = 0;
        lz_text("\n> ", 3, 0);
        for (i = 0; i < k; i++) {                    /* the live view shows the message */
            uoff[i] = lz_off();
            lz_text(vocab[ids[n - 1 - k + i]], vlen[ids[n - 1 - k + i]], 0);
            uend[i] = lz_off();
        }
        lz_text("\n", 1, 1);

        cr = cputime();                             /* read all but the last token */
        for (i = 0; i + 1 < n; i++) {
            int j = i - (n - 1 - k);                /* which word of the message, if any */
            if (j >= 0 && j < k) lz_hl(uoff[j], uend[j]); else lz_hl(0, 0);
            c0 = cputime();
            lz_tok_begin(pos, 1);
            forward(ids[i], pos++, 0);
            lz_tok_end(1, cputime() - c0);
        }
        cr = cputime() - cr;

        printf("bot>");
        fflush(stdout);
        tok = ids[n - 1];
        lz_hl(0, 0);
        while (pos < NCTX) {                        /* reply until <|end|> */
            if (got) lz_hl(g0, g1);                 /* the word just written goes back in */
            c0 = cputime();
            lz_tok_begin(pos, 0);
            forward(tok, pos++, 1);
            LZ_STAGE(2 * L + 3);
            best = argmax();
            dt = cputime() - c0;
            lz_tok_end(0, dt);
            cg += dt;
            steps++;
            if (best == END) { pend[npend++] = END; break; }
            g0 = lz_off();
            put_token(best, 1);
            g1 = lz_off();
            got++;
            tok = best;
            if (got >= REPLY_MAX) {                 /* too long: end the turn here */
                pend[npend++] = best;
                pend[npend++] = END;
                break;
            }
        }
        turns++;
        n_read += n - 1; c_read += cr;
        n_steps += steps; c_gen += cg; n_out += got;
        printf("\n     [read %d tokens in %.1f s, wrote %d at %.2f s/token CPU, context %d/%d]\n",
               n - 1, cr, got, steps ? cg / steps : 0.0, pos, NCTX);
    }
    lz_hl(0, 0);
    lz_finish();
    printf("\n=== results ===\n%d turns: %d tokens read at %.2f s/token, %d written at %.2f s/token (CPU)\n",
           turns, n_read, n_read ? c_read / n_read : 0.0, n_out, n_steps ? c_gen / n_steps : 0.0);
    return 0;
}

int main(int argc, char **argv)
{
    FILE *f;
    uint32_t np, ne = 0, nl = 0, *prompt, *expect = NULL;
    float *exp_logits = NULL;
    int steps = -1, verbose = 0, a, i, s, tok, mism = 0;
    double t0, c0, tt, tc, maxd = 0.0, ttot = 0.0, ctot = 0.0;
    const char *text = NULL;
    int interactive = 0;

    for (a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "-v")) verbose = 1;
        else if (!strcmp(argv[a], "-i")) interactive = 1;
        else if (!strcmp(argv[a], "-p") && a + 1 < argc) text = argv[++a];
        else steps = atoi(argv[a]);
    }
    for (i = 0; i < 65536; i++)
        lut[i] = half_to_float(i);
    for (i = 0; i < 256; i++)
        lut8[i] = (float)(signed char)i;

    load_model("MODEL.BIN");
    printf("chatrun - chat model, %s weights%s, fp32 math\n", DT == 2 ? "int8 (per-row scales)" : "fp16",
           RANK ? ", low rank" : "");
    lrt = malloc((RANK + 1) * sizeof(float));
    load_vocab("VOCAB.BIN");
    printf("[dbg] %d layers, %d heads, width %d, vocab %d, local window %d (mask %#x), rank %d\n",
           L, NH, C, V, WIN, (unsigned)LOCAL, RANK);
    if (interactive) {
        TMAX = NCTX;
        x = malloc(C * 4); xn = malloc(C * 4); qkv = malloc(3 * C * 4); hid = malloc(4 * C * 4);
        att = malloc(TMAX * 4); logits = malloc(V * 4);
        kc = calloc((size_t)L * TMAX * C, 4); vc = calloc((size_t)L * TMAX * C, 4);
        if (!x || !xn || !qkv || !hid || !att || !logits || !kc || !vc) { fprintf(stderr, "ERROR: OOM\n"); return 1; }
        return chat();
    }

    if (text) {                                 /* one user turn: <|user|> " "TEXT <|bot|> */
        int n = strlen(text), *ids = malloc((n + 4) * sizeof(int));
        char *t = malloc(n + 2);
        if (!bpe_load("MERGES.BIN")) { fprintf(stderr, "ERROR: MERGES.BIN\n"); return 1; }
        t[0] = ' ';
        memcpy(t + 1, text, n + 1);
        ids[0] = USER;
        np = 1 + bpe_encode(t, n + 1, ids + 1, n + 1);
        ids[np++] = BOT;
        free(t);
        prompt = malloc(np * 4);
        printf("[dbg] prompt tokens:");
        for (i = 0; i < (int)np; i++) {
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
    if (steps < 0) steps = ne ? (int)ne : 64;

    TMAX = np + steps;
    if (TMAX > NCTX) { fprintf(stderr, "ERROR: prompt + steps = %d, the model handles %d\n", TMAX, NCTX); return 1; }
    x = malloc(C * 4); xn = malloc(C * 4); qkv = malloc(3 * C * 4); hid = malloc(4 * C * 4);
    att = malloc(TMAX * 4); logits = malloc(V * 4);
    kc = calloc((size_t)L * TMAX * C, 4); vc = calloc((size_t)L * TMAX * C, 4);
    if (!x || !xn || !qkv || !hid || !att || !logits || !kc || !vc) { fprintf(stderr, "ERROR: OOM\n"); return 1; }

    printf("[dbg] prompt %u tokens, %d steps, EXPECT.BIN %s\n\n", np, steps, ne ? "found" : "not found");
    {   /* live view: named after the model folder, e.g. Chat-base */
        char cwd[256], name[32];
        const char *b = getcwd(cwd, sizeof cwd) ? strrchr(cwd, '/') : NULL;
        snprintf(name, sizeof name, "Chat-%s", b ? b + 1 : "?");
        lz_init(name, "MODEL.BIN", L, np, steps);
    }
    for (i = 0; i < (int)np; i++)
        put_token(prompt[i], 0);

    /* prompt: all but the last token only fill the KV cache */
    for (i = 0; i + 1 < (int)np; i++) {
        t0 = now(); c0 = cputime();
        lz_tok_begin(i, 1);
        forward(prompt[i], i, 0);
        lz_tok_end(1, cputime() - c0);
        if (verbose)
            fprintf(stderr, "\n[dbg] prompt token %d: %.1fs (cpu %.1fs)\n", i, now() - t0, cputime() - c0);
    }
    tok = prompt[np - 1];
    for (s = 0; s < steps; s++) {
        int best = 0;
        t0 = now(); c0 = cputime();
        lz_tok_begin(np - 1 + s, 0);
        forward(tok, np - 1 + s, 1);
        LZ_STAGE(2 * L + 3);
        for (i = 1; i < V; i++)
            if (logits[i] > logits[best]) best = i;
        tt = now() - t0; tc = cputime() - c0;
        lz_tok_end(0, tc);
        ttot += tt; ctot += tc;
        if (s == 0 && exp_logits && (int)nl == V)
            for (i = 0; i < V; i++)
                if (fabs(logits[i] - exp_logits[i]) > maxd) maxd = fabs(logits[i] - exp_logits[i]);
        if (expect && s < (int)ne && (int)expect[s] != best)
            mism++;
        put_token(best, 1);
        if (verbose)
            fprintf(stderr, "\n[dbg] step %d: token %d%s, %.1fs (cpu %.1fs)\n", s, best,
                    expect && s < (int)ne && (int)expect[s] != best ? " DIFFERS from PyTorch" : "", tt, tc);
        tok = best;
        if (text && best == END) {              /* reply finished */
            steps = s + 1;
            break;
        }
    }

    lz_finish();
    printf("\n\n=== results ===\n");
    if (ne) {
        printf("vs PyTorch:   %d of %d tokens differ, first-step logits max |diff| %.2e\n",
               mism, steps < (int)ne ? steps : (int)ne, maxd);
    }
    printf("wall time:    %.1f s/token\n", ttot / steps);
    printf("cpu time:     %.1f s/token (this process only)\n", ctot / steps);
    return 0;
}
