/*
 * cnn.c - tiny MNIST CNN inference for DOS (Open Watcom v2, DOS/4GW)
 *
 * Network (must match train.py):
 *   conv1 1->8, 5x5  -> ReLU -> maxpool 2x2   (28x28 -> 24x24 -> 12x12)
 *   conv2 8->16, 5x5 -> ReLU -> maxpool 2x2   (12x12 ->  8x8  ->  4x4)
 *   fc    256 -> 10
 *
 * Files expected in the current directory (8.3 names):
 *   WEIGHTS.BIN   "CNN1" + uint32 count + float32 weights (little-endian)
 *   TEST_IMG.IDX  MNIST IDX image file (subset)
 *   TEST_LBL.IDX  MNIST IDX label file (subset)
 *   EXPECT.BIN    optional: PyTorch's predictions, 1 byte per image
 *
 * Usage:  CNN [count] [-v] [-s SEED | -o]
 *   count  run <count> images
 *   -v     print every prediction
 *   -s     random sample with this seed (default: file order;
 *          under the visualizer a random sample, -o for file order)
 *
 * Linux build: live view with /data/bin/viz ./cnn [count]  (see viz/viz.c).
 * The DOS build (Open Watcom) compiles without the visualizer hooks.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __linux__
#include "vizshm.h"
#else
#define VZ_OP(i)
#define VZ_ROW(c, y)
#define vz 0
#define vz_desc(...)
#define vz_ready(n)
#define vz_image(i, l, p)
#define vz_result(...)
#define vz_finish()
#define getpid() 0
#endif

#define C1      8
#define C2      16
#define K       5
#define NCLS    10
#define FC_IN   (C2 * 4 * 4)

#define N_W1    (C1 * 1 * K * K)
#define N_B1    C1
#define N_W2    (C2 * C1 * K * K)
#define N_B2    C2
#define N_W3    (NCLS * FC_IN)
#define N_B3    NCLS
#define N_TOTAL (N_W1 + N_B1 + N_W2 + N_B2 + N_W3 + N_B3)

static float wbuf[N_TOTAL];
static float *w1, *b1, *w2, *b2, *w3, *b3;

/* activations; allocated in alloc_bufs() (shared with the visualizer if attached) */
static float (*in_img)[28];
static float (*a1)[24][24];
static float (*p1)[12][12];
static float (*a2)[8][8];
static float (*p2)[4][4];
static float *out;

static void alloc_bufs(void)
{
    static const long nf[6] = { 28 * 28, C1 * 24 * 24, C1 * 12 * 12, C2 * 8 * 8, FC_IN, NCLS };
    float *b[6];
    int i;
#ifdef __linux__
    if (vz_init("cnnv0", 6, nf, b, 1, 28, NCLS)) {
        /*      i  type        in in2 out cin  cout hin hout k  s  p */
        vz_desc(0, VZ_CONV,     0, -1, 1,  1,   C1, 28, 24, K, 1, 0);
        vz_desc(1, VZ_MAXPOOL,  1, -1, 2,  C1,  C1, 24, 12, 2, 2, 0);
        vz_desc(2, VZ_CONV,     2, -1, 3,  C1,  C2, 12,  8, K, 1, 0);
        vz_desc(3, VZ_MAXPOOL,  3, -1, 4,  C2,  C2,  8,  4, 2, 2, 0);
        vz_desc(4, VZ_FC,       4, -1, 5, FC_IN, NCLS, 1, 1, 0, 0, 0);
        printf("[dbg] visualizer attached\n");
    } else
#endif
    {
        for (i = 0; i < 6; i++)
            if (!(b[i] = calloc(nf[i], sizeof(float)))) { printf("ERROR: out of memory\n"); exit(1); }
    }
    in_img = (float (*)[28])b[0];
    a1 = (float (*)[24][24])b[1];
    p1 = (float (*)[12][12])b[2];
    a2 = (float (*)[8][8])b[3];
    p2 = (float (*)[4][4])b[4];
    out = b[5];
}

/* timing: wall clock and this process's CPU time */
static double now(void)
{
#ifdef __linux__
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}

static double cputime(void)
{
#ifdef __linux__
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}

/* small PRNG for picking test images: counter + murmur3 finalizer */
static unsigned rng_state;
static unsigned rnd(void)
{
    unsigned z = (rng_state += 0x9E3779B9U);
    z ^= z >> 16; z *= 0x85EBCA6BU;
    z ^= z >> 13; z *= 0xC2B2AE35U;
    return z ^ (z >> 16);
}

static unsigned long rd_be32(FILE *f)
{
    unsigned char b[4];
    if (fread(b, 1, 4, f) != 4)
        return 0xFFFFFFFFUL;
    return ((unsigned long)b[0] << 24) | ((unsigned long)b[1] << 16) |
           ((unsigned long)b[2] << 8)  |  (unsigned long)b[3];
}

static int load_weights(const char *fn)
{
    FILE *f;
    char magic[4];
    unsigned char cb[4];
    unsigned long cnt;
    size_t got;
    double sum = 0.0;
    int i;

    f = fopen(fn, "rb");
    if (!f) { printf("ERROR: cannot open %s\n", fn); return 0; }
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "CNN1", 4) != 0) {
        printf("ERROR: bad magic in %s\n", fn); fclose(f); return 0;
    }
    if (fread(cb, 1, 4, f) != 4) {
        printf("ERROR: truncated header in %s\n", fn); fclose(f); return 0;
    }
    cnt = (unsigned long)cb[0] | ((unsigned long)cb[1] << 8) |
          ((unsigned long)cb[2] << 16) | ((unsigned long)cb[3] << 24);
    if (cnt != (unsigned long)N_TOTAL) {
        printf("ERROR: %s has %lu weights, expected %d\n", fn, cnt, N_TOTAL);
        fclose(f); return 0;
    }
    got = fread(wbuf, sizeof(float), N_TOTAL, f);
    fclose(f);
    if (got != (size_t)N_TOTAL) {
        printf("ERROR: read %u of %d weights\n", (unsigned)got, N_TOTAL);
        return 0;
    }

    w1 = wbuf;
    b1 = w1 + N_W1;
    w2 = b1 + N_B1;
    b2 = w2 + N_W2;
    w3 = b2 + N_B2;
    b3 = w3 + N_W3;

    for (i = 0; i < N_TOTAL; i++)
        sum += wbuf[i];
    printf("[dbg] weights: %d floats (%lu bytes), checksum %.6f\n",
           N_TOTAL, (unsigned long)N_TOTAL * 4UL, sum);
    return 1;
}

static void conv1_relu(void)
{
    int o, y, x, ky, kx;
    float s;
    const float *w;

    for (o = 0; o < C1; o++) {
        w = w1 + o * K * K;
        for (y = 0; y < 24; y++) {
            for (x = 0; x < 24; x++) {
                s = b1[o];
                for (ky = 0; ky < K; ky++)
                    for (kx = 0; kx < K; kx++)
                        s += in_img[y + ky][x + kx] * w[ky * K + kx];
                a1[o][y][x] = (s > 0.0f) ? s : 0.0f;
            }
            VZ_ROW(o, y);
        }
    }
}

static void conv2_relu(void)
{
    int o, i, y, x, ky, kx;
    float s;
    const float *w;

    for (o = 0; o < C2; o++)
        for (y = 0; y < 8; y++) {
            for (x = 0; x < 8; x++) {
                s = b2[o];
                for (i = 0; i < C1; i++) {
                    w = w2 + (o * C1 + i) * K * K;
                    for (ky = 0; ky < K; ky++)
                        for (kx = 0; kx < K; kx++)
                            s += p1[i][y + ky][x + kx] * w[ky * K + kx];
                }
                a2[o][y][x] = (s > 0.0f) ? s : 0.0f;
            }
            VZ_ROW(o, y);
        }
}

/* 2x2 max pool, stride 2. src: ch x n x n, dst: ch x n/2 x n/2 */
static void maxpool(const float *src, float *dst, int ch, int n)
{
    int c, y, x, h = n / 2;
    const float *s;
    float m;

    for (c = 0; c < ch; c++)
        for (y = 0; y < h; y++)
            for (x = 0; x < h; x++) {
                s = src + c * n * n + (2 * y) * n + 2 * x;
                m = s[0];
                if (s[1] > m)     m = s[1];
                if (s[n] > m)     m = s[n];
                if (s[n + 1] > m) m = s[n + 1];
                dst[c * h * h + y * h + x] = m;
            }
}

static void fc(void)
{
    int o, i;
    float s;
    const float *w;
    const float *v = &p2[0][0][0];   /* flattened C,H,W like PyTorch */

    for (o = 0; o < NCLS; o++) {
        w = w3 + o * FC_IN;
        s = b3[o];
        for (i = 0; i < FC_IN; i++)
            s += w[i] * v[i];
        out[o] = s;
    }
}

static int forward(void)
{
    int i, best = 0;

    VZ_OP(0);
    conv1_relu();
    VZ_OP(1);
    maxpool(&a1[0][0][0], &p1[0][0][0], C1, 24);
    VZ_OP(2);
    conv2_relu();
    VZ_OP(3);
    maxpool(&a2[0][0][0], &p2[0][0][0], C2, 8);
    VZ_OP(4);
    fc();

    for (i = 1; i < NCLS; i++)
        if (out[i] > out[best])
            best = i;
    return best;
}

int main(int argc, char **argv)
{
    FILE *fi, *fl, *fe;
    unsigned long n, rows, cols, nl, i, limit = 0, total_recs, *pick;
    unsigned long correct = 0, mismatch = 0;
    unsigned char pix[28 * 28];
    int verbose = 0, a, pred, lbl, expct, y, x, order = -1;
    unsigned seed = 0;
    double t0, total, compute = 0.0, cpu0, c0, p0;

    for (a = 1; a < argc; a++) {
        if (strcmp(argv[a], "-v") == 0 || strcmp(argv[a], "-V") == 0)
            verbose = 1;
        else if (strcmp(argv[a], "-s") == 0 && a + 1 < argc) {
            seed = strtoul(argv[++a], NULL, 10);
            order = 0;
        } else if (strcmp(argv[a], "-o") == 0)
            order = 1;
        else
            limit = strtoul(argv[a], NULL, 10);
    }

    printf("cnn - CNN v0, tiny MNIST CNN for the 486\n");
    if (!load_weights("WEIGHTS.BIN"))
        return 1;
    alloc_bufs();

    fi = fopen("TEST_IMG.IDX", "rb");
    if (!fi) { printf("ERROR: cannot open TEST_IMG.IDX\n"); return 1; }
    if (rd_be32(fi) != 0x00000803UL) {
        printf("ERROR: TEST_IMG.IDX bad magic\n"); return 1;
    }
    n = rd_be32(fi); rows = rd_be32(fi); cols = rd_be32(fi);
    if (rows != 28 || cols != 28) { printf("ERROR: expected 28x28\n"); return 1; }

    fl = fopen("TEST_LBL.IDX", "rb");
    if (!fl) { printf("ERROR: cannot open TEST_LBL.IDX\n"); return 1; }
    if (rd_be32(fl) != 0x00000801UL) {
        printf("ERROR: TEST_LBL.IDX bad magic\n"); return 1;
    }
    nl = rd_be32(fl);
    if (nl != n) { printf("ERROR: image/label count mismatch\n"); return 1; }
    fe = fopen("EXPECT.BIN", "rb");
    total_recs = n;
    if (limit && limit < n)
        n = limit;

    /* which images to run: in order, or a random sample (partial shuffle) */
    pick = malloc(total_recs * sizeof(*pick));
    for (i = 0; i < total_recs; i++)
        pick[i] = i;
    if (order < 0)
        order = vz ? 0 : 1;                        /* visualizer: random by default */
    if (!order) {
        if (!seed)
            seed = (unsigned)time(NULL) ^ ((unsigned)getpid() << 16);
        rng_state = seed;
        for (i = 0; i < n; i++) {
            unsigned long j = i + rnd() % (total_recs - i), t = pick[i];
            pick[i] = pick[j];
            pick[j] = t;
        }
        printf("[dbg] random sample of %lu from %lu, seed %u (repeat with -s %u)\n",
               n, total_recs, seed, seed);
    }
    printf("[dbg] running %lu images, EXPECT.BIN %s\n\n", n, fe ? "found" : "not found");
    vz_ready(n);

    t0 = now();
    cpu0 = cputime();
    for (i = 0; i < n; i++) {
        fseek(fi, 16 + (long)pick[i] * 784, SEEK_SET);
        fseek(fl, 8 + (long)pick[i], SEEK_SET);
        if (fread(pix, 1, sizeof(pix), fi) != sizeof(pix) || (lbl = fgetc(fl)) == EOF) {
            printf("ERROR: short read on image %lu\n", pick[i]); return 1;
        }
        for (y = 0; y < 28; y++)
            for (x = 0; x < 28; x++)
                in_img[y][x] = pix[y * 28 + x] / 255.0f;
        vz_image(i, lbl, pix);

        c0 = now();
        p0 = cputime();
        pred = forward();
        p0 = cputime() - p0;
        c0 = now() - c0;
        compute += c0;

        if (pred == lbl)
            correct++;
        expct = -1;
        if (fe) {
            fseek(fe, (long)pick[i], SEEK_SET);
            expct = fgetc(fe);
            if (expct != EOF && expct != pred)
                mismatch++;
        }
        vz_result(i, pick[i], lbl, pred, out, correct, p0, c0);

        if (i == 0) {
            printf("[dbg] image 0 logits:");
            for (a = 0; a < NCLS; a++)
                printf(" %.4f", out[a]);
            printf("\n");
        }
        if (verbose)
            printf("img %4lu  #%-5lu label %d  pred %d%s%s\n", i, pick[i], lbl, pred,
                   pred == lbl ? "" : "  WRONG",
                   (expct >= 0 && expct != pred) ? "  (differs from PyTorch)" : "");
        else if ((i + 1) % 50 == 0)
            printf("  %4lu/%lu  acc %.1f%%  elapsed %.1fs\n", i + 1, n,
                   100.0 * correct / (i + 1), now() - t0);
        fflush(stdout);
    }
    total = now() - t0;
    cpu0 = cputime() - cpu0;
    vz_finish();

    printf("\n=== results ===\n");
    printf("images:       %lu\n", n);
    printf("correct:      %lu (%.2f%%)\n", correct, 100.0 * correct / n);
    if (fe)
        printf("vs PyTorch:   %lu mismatches\n", mismatch);
    printf("wall time:    %.2f s total, %.3f s/image\n", total, total / n);
    printf("compute only: %.2f s total, %.3f s/image, %.2f images/s\n",
           compute, compute / n, compute > 0 ? n / compute : 0.0);
    printf("cpu time:     %.2f s total, %.3f s/image (this process only)\n", cpu0, cpu0 / n);

    fclose(fi);
    fclose(fl);
    if (fe) fclose(fe);
    return 0;
}
