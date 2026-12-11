/*
 * cnnrun.c - generic CNN inference engine for the 486 (Linux).
 * Runs an op list exported by train.py (MODEL.BIN) over CIFAR-format test
 * records (TEST.BIN), compares with PyTorch (EXPECT.BIN), times every op.
 *
 * MODEL.BIN (little-endian):
 *   "CNNF", u32 version, n_ops, n_bufs, in_c, in_h, n_classes,
 *   f32 mean[3], std[3], then per op: u32 type, u32 fields..., f32 weights
 *   CONV    in out cin cout hin k stride pad relu | w[cout*cin*k*k] b[cout]
 *   MAXPOOL in out c hin                           (2x2, stride 2)
 *   ADD     a b out c h relu
 *   GAP     in out c h                             (global average pool)
 *   FC      in out nin nout relu                  | w[nout*nin] b[nout]
 *
 * Usage: ./cnnrun [count] [-v] [-s SEED | -o] [-m MODEL.BIN] [-t TEST.BIN]
 *   images are taken in file order, or a random sample with -s SEED;
 *   under the visualizer the default is a random sample (-o: in order)
 * Live view: /data/bin/viz ./cnnrun [count]   (see viz/viz.c)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "vizshm.h"

enum { OP_CONV = 1, OP_MAXPOOL, OP_ADD, OP_GAP, OP_FC };
static const char *opname[] = { "?", "conv", "maxpool", "add", "gap", "fc" };

typedef struct {
    int type;
    unsigned f[9];      /* raw fields as in the file */
    float *w, *b;
    long macs;
    int hout;
    double t;           /* accumulated seconds */
} Op;

static Op *ops;
static int nops, nbufs, in_c, in_h, ncls;
static float mean[3], stdv[3];
static float **buf;
static double wsum;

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

static unsigned rd32(FILE *f)
{
    unsigned char b[4];
    if (fread(b, 1, 4, f) != 4) {
        printf("ERROR: unexpected end of model file\n");
        exit(1);
    }
    return b[0] | (b[1] << 8) | ((unsigned)b[2] << 16) | ((unsigned)b[3] << 24);
}

static float *rdfloats(FILE *f, size_t n)
{
    float *p = malloc(n * sizeof(float));
    size_t i;
    if (!p || fread(p, sizeof(float), n, f) != n) {
        printf("ERROR: weight read failed\n");
        exit(1);
    }
    for (i = 0; i < n; i++)
        wsum += p[i];
    return p;
}

static void load_model(const char *fn)
{
    FILE *f = fopen(fn, "rb");
    char magic[4];
    int i, k, nf;
    long maxbuf, sz;
    size_t nw = 0;

    if (!f) { printf("ERROR: cannot open %s\n", fn); exit(1); }
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "CNNF", 4) != 0) {
        printf("ERROR: %s is not a CNNF model\n", fn); exit(1);
    }
    if (rd32(f) != 1) { printf("ERROR: unsupported model version\n"); exit(1); }
    nops = rd32(f); nbufs = rd32(f); in_c = rd32(f); in_h = rd32(f); ncls = rd32(f);
    if (fread(mean, 4, 3, f) != 3 || fread(stdv, 4, 3, f) != 3) {
        printf("ERROR: short header\n"); exit(1);
    }

    ops = calloc(nops, sizeof(Op));
    maxbuf = (long)in_c * in_h * in_h;
    for (i = 0; i < nops; i++) {
        Op *o = &ops[i];
        o->type = rd32(f);
        switch (o->type) {
        case OP_CONV:    nf = 9; break;
        case OP_MAXPOOL: nf = 4; break;
        case OP_ADD:     nf = 6; break;
        case OP_GAP:     nf = 4; break;
        case OP_FC:      nf = 5; break;
        default: printf("ERROR: unknown op type %d\n", o->type); exit(1);
        }
        for (k = 0; k < nf; k++)
            o->f[k] = rd32(f);

        sz = 0;
        if (o->type == OP_CONV) {
            unsigned cin = o->f[2], cout = o->f[3], hin = o->f[4], kk = o->f[5];
            unsigned st = o->f[6], pad = o->f[7];
            o->hout = (hin + 2 * pad - kk) / st + 1;
            o->w = rdfloats(f, (size_t)cout * cin * kk * kk);
            o->b = rdfloats(f, cout);
            nw += (size_t)cout * cin * kk * kk + cout;
            o->macs = (long)cout * o->hout * o->hout * cin * kk * kk;
            sz = (long)cout * o->hout * o->hout;
        } else if (o->type == OP_MAXPOOL) {
            o->hout = o->f[3] / 2;
            sz = (long)o->f[2] * o->hout * o->hout;
        } else if (o->type == OP_ADD) {
            sz = (long)o->f[3] * o->f[4] * o->f[4];
        } else if (o->type == OP_GAP) {
            sz = o->f[2];
        } else if (o->type == OP_FC) {
            o->w = rdfloats(f, (size_t)o->f[3] * o->f[2]);
            o->b = rdfloats(f, o->f[3]);
            nw += (size_t)o->f[3] * o->f[2] + o->f[3];
            o->macs = (long)o->f[2] * o->f[3];
            sz = o->f[3];
        }
        if (sz > maxbuf)
            maxbuf = sz;
    }
    fclose(f);

    buf = malloc(nbufs * sizeof(float *));
    {
        /* model name for the visualizer = name of the current directory */
        static char cwd[256];
        const char *name = getcwd(cwd, sizeof(cwd)) ? strrchr(cwd, '/') + 1 : "cnnf";
        long nf[VZ_MAXBUFS];
        for (i = 0; i < nbufs && i < VZ_MAXBUFS; i++)
            nf[i] = maxbuf;
        if (vz_init(name, nbufs, nf, buf, in_c, in_h, ncls)) {
            for (i = 0; i < nops; i++) {
                Op *o = &ops[i];
                unsigned *f = o->f;
                switch (o->type) {
                case OP_CONV:    vz_desc(i, VZ_CONV, f[0], -1, f[1], f[2], f[3], f[4], o->hout, f[5], f[6], f[7]); break;
                case OP_MAXPOOL: vz_desc(i, VZ_MAXPOOL, f[0], -1, f[1], f[2], f[2], f[3], o->hout, 2, 2, 0); break;
                case OP_ADD:     vz_desc(i, VZ_ADD, f[0], f[1], f[2], f[3], f[3], f[4], f[4], 0, 0, 0); break;
                case OP_GAP:     vz_desc(i, VZ_GAP, f[0], -1, f[1], f[2], f[2], f[3], 1, 0, 0, 0); break;
                case OP_FC:      vz_desc(i, VZ_FC, f[0], -1, f[1], f[2], f[3], 1, 1, 0, 0, 0); break;
                }
            }
            printf("[dbg] visualizer attached (%s)\n", name);
        } else {
            for (i = 0; i < nbufs; i++) {
                buf[i] = malloc(maxbuf * sizeof(float));
                if (!buf[i]) { printf("ERROR: out of memory\n"); exit(1); }
            }
        }
    }
    printf("[dbg] model: %d ops, %lu weights (%.1f KB), %d buffers x %ld floats\n",
           nops, (unsigned long)nw, nw * 4 / 1024.0, nbufs, maxbuf);
    printf("[dbg] weight checksum %.6f\n", wsum);
}

/* ---------------------------------------------------------------- ops */
static void op_conv(const Op *o)
{
    const float *in = buf[o->f[0]];
    float *out = buf[o->f[1]];
    int cin = o->f[2], cout = o->f[3], hin = o->f[4], K = o->f[5];
    int S = o->f[6], P = o->f[7], relu = o->f[8], ho = o->hout;
    int oc, ic, oy, ox, ky, kx, iy, ix;
    float s;
    const float *wk, *ip;

    for (oc = 0; oc < cout; oc++)
        for (oy = 0; oy < ho; oy++) {
            for (ox = 0; ox < ho; ox++) {
                s = o->b[oc];
                for (ic = 0; ic < cin; ic++) {
                    wk = o->w + ((long)oc * cin + ic) * K * K;
                    ip = in + (long)ic * hin * hin;
                    for (ky = 0; ky < K; ky++) {
                        iy = oy * S - P + ky;
                        if (iy < 0 || iy >= hin)
                            continue;
                        for (kx = 0; kx < K; kx++) {
                            ix = ox * S - P + kx;
                            if (ix < 0 || ix >= hin)
                                continue;
                            s += ip[iy * hin + ix] * wk[ky * K + kx];
                        }
                    }
                }
                out[((long)oc * ho + oy) * ho + ox] = (relu && s < 0.0f) ? 0.0f : s;
            }
            VZ_ROW(oc, oy);
        }
}

static void op_maxpool(const Op *o)
{
    const float *in = buf[o->f[0]];
    float *out = buf[o->f[1]];
    int c = o->f[2], n = o->f[3], h = o->hout, ch, y, x;
    const float *s;
    float m;

    for (ch = 0; ch < c; ch++)
        for (y = 0; y < h; y++)
            for (x = 0; x < h; x++) {
                s = in + (long)ch * n * n + (2 * y) * n + 2 * x;
                m = s[0];
                if (s[1] > m)     m = s[1];
                if (s[n] > m)     m = s[n];
                if (s[n + 1] > m) m = s[n + 1];
                out[((long)ch * h + y) * h + x] = m;
            }
}

static void op_add(const Op *o)
{
    const float *a = buf[o->f[0]], *b = buf[o->f[1]];
    float *out = buf[o->f[2]];
    long i, n = (long)o->f[3] * o->f[4] * o->f[4];
    int relu = o->f[5];
    float s;

    for (i = 0; i < n; i++) {
        s = a[i] + b[i];
        out[i] = (relu && s < 0.0f) ? 0.0f : s;
    }
}

static void op_gap(const Op *o)
{
    const float *in = buf[o->f[0]];
    float *out = buf[o->f[1]];
    int c = o->f[2], hw = o->f[3] * o->f[3], ch, i;
    float s;

    for (ch = 0; ch < c; ch++) {
        s = 0.0f;
        for (i = 0; i < hw; i++)
            s += in[(long)ch * hw + i];
        out[ch] = s / hw;
    }
}

static void op_fc(const Op *o)
{
    const float *in = buf[o->f[0]];
    float *out = buf[o->f[1]];
    int nin = o->f[2], nout = o->f[3], relu = o->f[4], i, j;
    float s;

    for (j = 0; j < nout; j++) {
        s = o->b[j];
        for (i = 0; i < nin; i++)
            s += o->w[(long)j * nin + i] * in[i];
        out[j] = (relu && s < 0.0f) ? 0.0f : s;
    }
}

static int forward(void)
{
    int i, best = 0;
    const float *logits;
    double t0, t1;

    for (i = 0; i < nops; i++) {
        Op *o = &ops[i];
        VZ_OP(i);
        t0 = now();
        switch (o->type) {
        case OP_CONV:    op_conv(o);    break;
        case OP_MAXPOOL: op_maxpool(o); break;
        case OP_ADD:     op_add(o);     break;
        case OP_GAP:     op_gap(o);     break;
        case OP_FC:      op_fc(o);      break;
        }
        t1 = now();
        o->t += t1 - t0;
    }
    logits = buf[ops[nops - 1].f[1]];
    for (i = 1; i < ncls; i++)
        if (logits[i] > logits[best])
            best = i;
    return best;
}

/* --------------------------------------------------------------- main */
int main(int argc, char **argv)
{
    const char *mfile = "MODEL.BIN", *tfile = "TEST.BIN";
    FILE *ft, *fe;
    unsigned char rec[3074];
    unsigned long n, i, limit = 0, correct = 0, mismatch = 0, total_recs, *pick;
    int a, c, p, pred, lbl, expct, verbose = 0, order = -1;   /* -1: decide below */
    unsigned seed = 0;
    double t0, total, compute = 0.0, c0, cpu0, p0;
    long tmacs = 0;
    const float *logits;

    for (a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "-v"))
            verbose = 1;
        else if (!strcmp(argv[a], "-m") && a + 1 < argc)
            mfile = argv[++a];
        else if (!strcmp(argv[a], "-t") && a + 1 < argc)
            tfile = argv[++a];
        else if (!strcmp(argv[a], "-s") && a + 1 < argc) {
            seed = strtoul(argv[++a], NULL, 10);
            order = 0;
        } else if (!strcmp(argv[a], "-o"))
            order = 1;
        else
            limit = strtoul(argv[a], NULL, 10);
    }

    printf("cnnrun - generic CNN inference for the 486\n");
    load_model(mfile);
    if (in_c != 3 || in_h != 32) { printf("ERROR: expected 3x32x32 input\n"); return 1; }
    for (i = 0; i < (unsigned long)nops; i++)
        tmacs += ops[i].macs;
    printf("[dbg] %.2fM MACs per image\n", tmacs / 1e6);

    ft = fopen(tfile, "rb");
    if (!ft) { printf("ERROR: cannot open %s\n", tfile); return 1; }
    fseek(ft, 0, SEEK_END);
    total_recs = n = ftell(ft) / 3074;
    fe = fopen("EXPECT.BIN", "rb");
    if (limit && limit < n)
        n = limit;

    /* which records to run: in order, or a random sample (partial shuffle) */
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
        fseek(ft, (long)pick[i] * 3074, SEEK_SET);
        if (fread(rec, 1, 3074, ft) != 3074) { printf("ERROR: short read\n"); return 1; }
        lbl = rec[1];                                  /* fine label */
        for (c = 0; c < 3; c++)
            for (p = 0; p < 1024; p++)
                buf[0][c * 1024 + p] = (rec[2 + c * 1024 + p] / 255.0f - mean[c]) / stdv[c];
        vz_image(i, lbl, rec + 2);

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
        vz_result(i, pick[i], lbl, pred, buf[ops[nops - 1].f[1]], correct, p0, c0);
        if (i == 0) {
            logits = buf[ops[nops - 1].f[1]];
            printf("[dbg] image 0 logits (first 10):");
            for (a = 0; a < 10 && a < ncls; a++)
                printf(" %.4f", logits[a]);
            printf("\n");
        }
        if (verbose)
            printf("img %4lu  #%-5lu label %3d  pred %3d%s%s  (%.1fs)\n", i, pick[i], lbl, pred,
                   pred == lbl ? "" : "  wrong",
                   (expct >= 0 && expct != pred) ? "  DIFFERS FROM PYTORCH" : "",
                   now() - t0);
        else if ((i + 1) % 10 == 0)
            printf("  %4lu/%lu  acc %.1f%%  elapsed %.0fs\n", i + 1, n,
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
    printf("wall time:    %.1f s total, %.2f s/image\n", total, total / n);
    printf("compute only: %.1f s total, %.2f s/image, %.3fM MAC/s\n",
           compute, compute / n, compute > 0 ? tmacs * (double)n / compute / 1e6 : 0.0);
    printf("cpu time:     %.1f s total, %.2f s/image (this process only)\n", cpu0, cpu0 / n);

    printf("\nper-op (avg per image):\n");
    printf("  #   op       out-shape         MACs        ms      %%   cyc/MAC@33MHz\n");
    for (a = 0; a < nops; a++) {
        Op *o = &ops[a];
        double ms = 1000.0 * o->t / n;
        int ch = 0, hh = 0;
        if (o->type == OP_CONV)    { ch = o->f[3]; hh = o->hout; }
        if (o->type == OP_MAXPOOL) { ch = o->f[2]; hh = o->hout; }
        if (o->type == OP_ADD)     { ch = o->f[3]; hh = o->f[4]; }
        if (o->type == OP_GAP)     { ch = o->f[2]; hh = 1; }
        if (o->type == OP_FC)      { ch = o->f[3]; hh = 1; }
        char shape[24];
        snprintf(shape, sizeof(shape), "%dx%dx%d", ch, hh, hh);
        printf("  %-3d %-8s %-12s %9ld %9.1f %6.1f", a, opname[o->type],
               shape, o->macs, ms, compute > 0 ? 100.0 * o->t / compute : 0.0);
        if (o->macs)
            printf("   %6.1f", (o->t / n) * 33e6 / o->macs);
        printf("\n");
    }

    fclose(ft);
    if (fe) fclose(fe);
    return 0;
}
