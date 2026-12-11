/*
 * vizshm.h - lets a model program publish its live state to the visualizer.
 *
 * The visualizer (viz) starts the model with VIZ_SHM=<file> in the
 * environment. The model then keeps its activation buffers inside that file
 * (mmap, so viz reads them directly) and writes a small status block as it
 * runs. Without VIZ_SHM every hook is one not-taken branch and the buffers
 * are ordinary malloc memory, so benchmark runs are unchanged.
 *
 * Header-only: include it in exactly one .c file.
 */
#ifndef VIZSHM_H
#define VIZSHM_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>

#define VZ_MAGIC   0x5A49564DU      /* "MVIZ" */
#define VZ_VERSION 3
#define VZ_MAXOPS  64
#define VZ_MAXBUFS 12
#define VZ_MAXCLS  128
#define VZ_MAXREC  1000             /* per-image results kept for the result pages */

enum { VZ_CONV = 1, VZ_MAXPOOL, VZ_ADD, VZ_GAP, VZ_FC };   /* same codes as CNNF */

typedef struct {
    int32_t type, in, in2, out;     /* buffer indices; in2 = second ADD input, else -1 */
    int32_t cin, cout, hin, hout;   /* channels (features for FC), spatial sizes */
    int32_t k, stride, pad;
} VzOp;

/* one per image, followed by float logits[ncls] and the raw image bytes */
typedef struct {
    int32_t index, label, pred;     /* index = position in the test file */
    float cpu, wall;                /* seconds for this image */
} VzRec;

typedef struct {
    uint32_t magic, version, size;
    char name[16];
    int32_t nops, nbufs, in_c, in_h, ncls, img_total;
    uint32_t buf_off[VZ_MAXBUFS];   /* byte offsets of the float buffers */
    uint32_t img_off;               /* raw input image, in_c planes of in_h*in_h bytes */
    uint32_t rec_off, rec_size;     /* per-image records (VzRec + logits + image) */
    int32_t nrec;
    VzOp op[VZ_MAXOPS];
    /* written by the visualizer */
    volatile int32_t delay_us;      /* sleep after each output row (viewing slow-down) */
    volatile int32_t attached;      /* set once viz has read the layout */
    /* written by the model */
    volatile int32_t ready, finished;
    volatile int32_t img, label, op_cur, oc, oy;        /* oy = last finished output row */
    volatile int32_t res_seq, res_img, res_label, res_pred, n_done, n_correct;
    volatile float logits[VZ_MAXCLS];                   /* of image res_img */
} VzHdr;

#ifndef VZ_TYPES_ONLY          /* viz.c only needs the layout */
static VzHdr *vz;
static int vz_fd = -1;
static char *vz_recs;

#define VZ_OP(i)     do { if (vz) { vz->op_cur = (i); vz->oc = 0; vz->oy = -1; } } while (0)
#define VZ_ROW(c, y) do { if (vz) vz_row((c), (y)); } while (0)

static void vz_row(int c, int y)
{
    vz->oc = c;
    vz->oy = y;
    if (vz->delay_us > 0)
        usleep(vz->delay_us);
}

/* Returns 1 if a visualizer is attached; bufs[] then point into shared memory.
   Returns 0 otherwise and the caller allocates its buffers as usual. */
static int vz_init(const char *name, int nbufs, const long *nfloats, float **bufs,
                   int in_c, int in_h, int ncls)
{
    const char *path = getenv("VIZ_SHM"), *d;
    uint32_t off, size;
    int fd, i;
    void *p;

    if (!path)
        return 0;
    if (nbufs > VZ_MAXBUFS || ncls > VZ_MAXCLS) {
        fprintf(stderr, "vizshm: model too large for the visualizer\n");
        return 0;
    }
    off = (sizeof(VzHdr) + 63) & ~63U;
    for (i = 0; i < nbufs; i++)
        off += ((uint32_t)nfloats[i] * 4 + 63) & ~63U;
    size = off + in_c * in_h * in_h;

    fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0 || ftruncate(fd, size) < 0) {
        perror("vizshm");
        if (fd >= 0) close(fd);
        return 0;
    }
    p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { perror("vizshm: mmap"); close(fd); return 0; }
    vz_fd = fd;                                 /* kept open: vz_ready() adds the records */

    vz = p;                                     /* file starts zeroed */
    vz->version = VZ_VERSION;
    vz->size = size;
    strncpy(vz->name, name, sizeof(vz->name) - 1);
    vz->nbufs = nbufs;
    vz->in_c = in_c;
    vz->in_h = in_h;
    vz->ncls = ncls;
    vz->op_cur = -1;
    vz->img = -1;
    off = (sizeof(VzHdr) + 63) & ~63U;
    for (i = 0; i < nbufs; i++) {
        vz->buf_off[i] = off;
        bufs[i] = (float *)((char *)p + off);
        off += ((uint32_t)nfloats[i] * 4 + 63) & ~63U;
    }
    vz->img_off = off;
    if ((d = getenv("VIZ_DELAY_US")) != NULL)
        vz->delay_us = atoi(d);
    vz->magic = VZ_MAGIC;
    return 1;
}

static void vz_desc(int i, int type, int in, int in2, int out, int cin, int cout,
                    int hin, int hout, int k, int stride, int pad)
{
    VzOp *o;
    if (!vz || i >= VZ_MAXOPS)
        return;
    o = &vz->op[i];
    o->type = type; o->in = in; o->in2 = in2; o->out = out;
    o->cin = cin; o->cout = cout; o->hin = hin; o->hout = hout;
    o->k = k; o->stride = stride; o->pad = pad;
    if (i >= vz->nops)
        vz->nops = i + 1;
}

static void vz_ready(int img_total)
{
    int i, n = img_total < VZ_MAXREC ? img_total : VZ_MAXREC;
    uint32_t off, rs;
    void *p;
    if (!vz) return;
    off = (vz->size + 4095) & ~4095U;
    rs = (sizeof(VzRec) + vz->ncls * 4 + vz->in_c * vz->in_h * vz->in_h + 15) & ~15U;
    /* per-image records go in a second mapping at the end of the file */
    if (n > 0 && ftruncate(vz_fd, off + (uint32_t)n * rs) == 0 &&
        (p = mmap(NULL, (size_t)n * rs, PROT_READ | PROT_WRITE, MAP_SHARED, vz_fd, off)) != MAP_FAILED) {
        vz_recs = p;
        vz->rec_off = off;
        vz->rec_size = rs;
        vz->nrec = n;
        vz->size = off + n * rs;
    }
    close(vz_fd);
    vz->img_total = img_total;
    vz->ready = 1;
    for (i = 0; i < 300 && !vz->attached; i++)     /* give viz up to 3 s to attach */
        usleep(10000);
}

static void vz_image(int i, int label, const unsigned char *raw)
{
    if (!vz) return;
    memcpy((char *)vz + vz->img_off, raw, vz->in_c * vz->in_h * vz->in_h);
    vz->label = label;
    vz->op_cur = -1;
    vz->img = i;
}

static void vz_result(int i, long index, int label, int pred, const float *logits,
                      int n_correct, double cpu, double wall)
{
    int k;
    if (!vz) return;
    if (i < vz->nrec) {
        VzRec *r = (VzRec *)(vz_recs + (long)i * vz->rec_size);
        float *z = (float *)(r + 1);
        r->index = index;
        r->label = label;
        r->pred = pred;
        r->cpu = cpu;
        r->wall = wall;
        memcpy(z, logits, vz->ncls * sizeof(float));
        memcpy(z + vz->ncls, (char *)vz + vz->img_off, vz->in_c * vz->in_h * vz->in_h);
    }
    for (k = 0; k < vz->ncls; k++)
        vz->logits[k] = logits[k];
    vz->res_img = i;
    vz->res_label = label;
    vz->res_pred = pred;
    vz->n_done = i + 1;
    vz->n_correct = n_correct;
    vz->res_seq++;
}

static void vz_finish(void)
{
    if (vz) vz->finished = 1;
}
#endif

#endif
