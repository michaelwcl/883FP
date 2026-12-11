/*
 * lenet5.c - LeNet-5 (ReLU / max-pool variant) MNIST inference for the 486 (Linux)
 *
 * Network (must match train.py):
 *   conv1 1->6,  5x5, pad 2 -> ReLU -> maxpool 2   (28 -> 28 -> 14)
 *   conv2 6->16, 5x5        -> ReLU -> maxpool 2   (14 -> 10 -> 5)
 *   fc1 400->120 ReLU, fc2 120->84 ReLU, fc3 84->10
 *
 * Files in the current directory: WEIGHTS.BIN, TEST_IMG.IDX, TEST_LBL.IDX,
 * optional EXPECT.BIN (PyTorch predictions).
 *
 * Usage: ./lenet5 [count] [-v] [-s SEED | -o]
 *   -s random sample with this seed (default: file order; under the
 *      visualizer a random sample, -o for file order)
 * Live view: /data/bin/viz ./lenet5 [count]   (see viz/viz.c)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "vizshm.h"

#define K 5

/* parameter counts, in file order */
#define N_C1W (6 * 1 * K * K)
#define N_C1B 6
#define N_C2W (16 * 6 * K * K)
#define N_C2B 16
#define N_F1W (120 * 400)
#define N_F1B 120
#define N_F2W (84 * 120)
#define N_F2B 84
#define N_F3W (10 * 84)
#define N_F3B 10
#define N_TOTAL (N_C1W + N_C1B + N_C2W + N_C2B + N_F1W + N_F1B + N_F2W + N_F2B + N_F3W + N_F3B)

static float wbuf[N_TOTAL];
static float *c1w, *c1b, *c2w, *c2b, *f1w, *f1b, *f2w, *f2b, *f3w, *f3b;

/* activations; allocated in alloc_bufs() (shared with the visualizer if attached) */
static float (*in_pad)[32][32];   /* 28x28 image with 2-pixel zero border */
static float (*a1)[28][28];
static float (*p1)[14][14];
static float (*a2)[10][10];
static float (*p2)[5][5];
static float *h1, *h2, *out;

static void alloc_bufs(void)
{
    static const long nf[8] = { 32 * 32, 6 * 28 * 28, 6 * 14 * 14, 16 * 10 * 10, 400, 120, 84, 10 };
    float *b[8];
    int i;

    if (vz_init("lenet5", 8, nf, b, 1, 28, 10)) {
        /*      i  type        in in2 out cin cout hin hout k  s  p */
        vz_desc(0, VZ_CONV,     0, -1, 1,   1,   6, 32, 28, 5, 1, 0);
        vz_desc(1, VZ_MAXPOOL,  1, -1, 2,   6,   6, 28, 14, 2, 2, 0);
        vz_desc(2, VZ_CONV,     2, -1, 3,   6,  16, 14, 10, 5, 1, 0);
        vz_desc(3, VZ_MAXPOOL,  3, -1, 4,  16,  16, 10,  5, 2, 2, 0);
        vz_desc(4, VZ_FC,       4, -1, 5, 400, 120,  1,  1, 0, 0, 0);
        vz_desc(5, VZ_FC,       5, -1, 6, 120,  84,  1,  1, 0, 0, 0);
        vz_desc(6, VZ_FC,       6, -1, 7,  84,  10,  1,  1, 0, 0, 0);
        printf("[dbg] visualizer attached\n");
    } else {
        for (i = 0; i < 8; i++)
            if (!(b[i] = calloc(nf[i], sizeof(float)))) { printf("ERROR: out of memory\n"); exit(1); }
    }
    in_pad = (float (*)[32][32])b[0];
    a1 = (float (*)[28][28])b[1];
    p1 = (float (*)[14][14])b[2];
    a2 = (float (*)[10][10])b[3];
    p2 = (float (*)[5][5])b[4];
    h1 = b[5]; h2 = b[6]; out = b[7];
}

/* per-layer timing, seconds, summed over all images */
enum { T_CONV1, T_POOL1, T_CONV2, T_POOL2, T_FC, T_N };
static const char *tname[T_N] = { "conv1", "pool1", "conv2", "pool2", "fc1-3" };
static double tsum[T_N];

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* CPU time of this process: excludes the visualizer and any viewing delay */
static double cputime(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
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
           ((unsigned long)b[2] << 8) | (unsigned long)b[3];
}

static int load_weights(const char *fn)
{
    FILE *f = fopen(fn, "rb");
    char magic[4];
    unsigned char cb[4];
    unsigned long cnt;
    double sum = 0.0;
    float *p;
    int i;

    if (!f) { printf("ERROR: cannot open %s\n", fn); return 0; }
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "LEN5", 4) != 0 ||
        fread(cb, 1, 4, f) != 4) {
        printf("ERROR: bad header in %s\n", fn); fclose(f); return 0;
    }
    cnt = cb[0] | (cb[1] << 8) | ((unsigned long)cb[2] << 16) | ((unsigned long)cb[3] << 24);
    if (cnt != (unsigned long)N_TOTAL) {
        printf("ERROR: %s has %lu weights, expected %d\n", fn, cnt, N_TOTAL);
        fclose(f); return 0;
    }
    if (fread(wbuf, sizeof(float), N_TOTAL, f) != (size_t)N_TOTAL) {
        printf("ERROR: short read on %s\n", fn); fclose(f); return 0;
    }
    fclose(f);

    p = wbuf;
    c1w = p; p += N_C1W;  c1b = p; p += N_C1B;
    c2w = p; p += N_C2W;  c2b = p; p += N_C2B;
    f1w = p; p += N_F1W;  f1b = p; p += N_F1B;
    f2w = p; p += N_F2W;  f2b = p; p += N_F2B;
    f3w = p; p += N_F3W;  f3b = p;

    for (i = 0; i < N_TOTAL; i++)
        sum += wbuf[i];
    printf("[dbg] weights: %d floats (%d bytes), checksum %.6f\n", N_TOTAL, N_TOTAL * 4, sum);
    return 1;
}

/* valid 5x5 convolution + bias + ReLU.
   in: cin x hin x hin, out: cout x (hin-4) x (hin-4), w: cout x cin x 5 x 5 */
static void conv_relu(const float *in, int cin, int hin,
                      const float *w, const float *b, int cout, float *o)
{
    int ho = hin - K + 1;
    int oc, ic, y, x, ky, kx;
    float s;
    const float *wk, *ip;

    for (oc = 0; oc < cout; oc++)
        for (y = 0; y < ho; y++) {
            for (x = 0; x < ho; x++) {
                s = b[oc];
                for (ic = 0; ic < cin; ic++) {
                    wk = w + (oc * cin + ic) * K * K;
                    ip = in + ic * hin * hin + y * hin + x;
                    for (ky = 0; ky < K; ky++)
                        for (kx = 0; kx < K; kx++)
                            s += ip[ky * hin + kx] * wk[ky * K + kx];
                }
                o[oc * ho * ho + y * ho + x] = (s > 0.0f) ? s : 0.0f;
            }
            VZ_ROW(oc, y);
        }
}

/* 2x2 max pool, stride 2 */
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

/* fully connected: o = W v + b, optional ReLU */
static void fc(const float *v, int nin, const float *w, const float *b,
               int nout, float *o, int relu)
{
    int i, j;
    float s;
    for (j = 0; j < nout; j++) {
        s = b[j];
        for (i = 0; i < nin; i++)
            s += w[j * nin + i] * v[i];
        o[j] = (relu && s < 0.0f) ? 0.0f : s;
    }
}

static int forward(void)
{
    double t0, t1;
    int i, best = 0;

    t0 = now();
    VZ_OP(0);
    conv_relu(&in_pad[0][0][0], 1, 32, c1w, c1b, 6, &a1[0][0][0]);
    t1 = now(); tsum[T_CONV1] += t1 - t0; t0 = t1;
    VZ_OP(1);
    maxpool(&a1[0][0][0], &p1[0][0][0], 6, 28);
    t1 = now(); tsum[T_POOL1] += t1 - t0; t0 = t1;
    VZ_OP(2);
    conv_relu(&p1[0][0][0], 6, 14, c2w, c2b, 16, &a2[0][0][0]);
    t1 = now(); tsum[T_CONV2] += t1 - t0; t0 = t1;
    VZ_OP(3);
    maxpool(&a2[0][0][0], &p2[0][0][0], 16, 10);
    t1 = now(); tsum[T_POOL2] += t1 - t0; t0 = t1;
    VZ_OP(4);
    fc(&p2[0][0][0], 400, f1w, f1b, 120, h1, 1);
    VZ_OP(5);
    fc(h1, 120, f2w, f2b, 84, h2, 1);
    VZ_OP(6);
    fc(h2, 84, f3w, f3b, 10, out, 0);
    t1 = now(); tsum[T_FC] += t1 - t0;

    for (i = 1; i < 10; i++)
        if (out[i] > out[best])
            best = i;
    return best;
}

int main(int argc, char **argv)
{
    FILE *fi, *fl, *fe;
    unsigned long n, nl, i, limit = 0, correct = 0, mismatch = 0, total_recs, *pick;
    unsigned char pix[28 * 28];
    int verbose = 0, a, y, x, pred, lbl, expct, order = -1;
    unsigned seed = 0;
    double t0, total, compute = 0.0, cpu0;

    for (a = 1; a < argc; a++) {
        if (strcmp(argv[a], "-v") == 0)
            verbose = 1;
        else if (strcmp(argv[a], "-s") == 0 && a + 1 < argc) {
            seed = strtoul(argv[++a], NULL, 10);
            order = 0;
        } else if (strcmp(argv[a], "-o") == 0)
            order = 1;
        else
            limit = strtoul(argv[a], NULL, 10);
    }

    printf("lenet5 - LeNet-5 MNIST inference for the 486\n");
    if (!load_weights("WEIGHTS.BIN"))
        return 1;
    alloc_bufs();

    fi = fopen("TEST_IMG.IDX", "rb");
    fl = fopen("TEST_LBL.IDX", "rb");
    if (!fi || !fl) { printf("ERROR: missing TEST_IMG.IDX / TEST_LBL.IDX\n"); return 1; }
    if (rd_be32(fi) != 0x803UL || rd_be32(fl) != 0x801UL) {
        printf("ERROR: bad IDX magic\n"); return 1;
    }
    n = rd_be32(fi); rd_be32(fi); rd_be32(fi);
    nl = rd_be32(fl);
    if (n != nl) { printf("ERROR: image/label count mismatch\n"); return 1; }
    fe = fopen("EXPECT.BIN", "rb");
    printf("[dbg] images: %lu, EXPECT.BIN %s\n", n, fe ? "found" : "not found");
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
    printf("[dbg] running %lu images\n\n", n);

    vz_ready(n);
    t0 = now();
    cpu0 = cputime();
    for (i = 0; i < n; i++) {
        double c0, p0;
        fseek(fi, 16 + (long)pick[i] * 784, SEEK_SET);
        fseek(fl, 8 + (long)pick[i], SEEK_SET);
        if (fread(pix, 1, sizeof(pix), fi) != sizeof(pix) || (lbl = fgetc(fl)) == EOF) {
            printf("ERROR: short read at image %lu\n", pick[i]); return 1;
        }
        for (y = 0; y < 28; y++)
            for (x = 0; x < 28; x++)
                in_pad[0][y + 2][x + 2] = pix[y * 28 + x] / 255.0f;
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
            for (a = 0; a < 10; a++)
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
    printf("\nper-layer (avg per image):\n");
    for (a = 0; a < T_N; a++)
        printf("  %-6s %8.2f ms  %5.1f%%\n", tname[a], 1000.0 * tsum[a] / n,
               compute > 0 ? 100.0 * tsum[a] / compute : 0.0);

    fclose(fi);
    fclose(fl);
    if (fe) fclose(fe);
    return 0;
}
