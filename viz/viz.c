/*
 * viz.c - live VGA view of a model running on the 486.
 *
 * Starts the model program as a child with VIZ_SHM set, then every 1/HZ
 * seconds reads the model's published state (vizshm.h) and draws it:
 * the op pipeline, the current layer's input, its output channels as they
 * finish, progress, the image itself, and the prediction for each image. The model's own output still prints to the
 * terminal, so run it over SSH (use ssh -t so Ctrl+C reaches it):
 *
 *   ssh -t cyberstar 'cd /data/cifar100/minivgg && /data/bin/viz ./cnnrun 3'
 *
 * Usage: viz [-r HZ] [-d US] [-w SEC] [-l LABELS.TXT] program [args...]
 *   -r HZ   redraw rate (default per model, 5 for most)
 *   -d US   model sleeps US microseconds after each output row (default per model)
 *   -w SEC  exit this many seconds after the model finishes
 *           (default: keep the last picture until Ctrl+C)
 *   -l FILE class names, one per line (default LABELS.TXT if present)
 *
 * Space (486 keyboard or terminal) pauses and resumes the model
 * during the live view; a paused model is stopped, so its CPU time is unaffected.
 * When the model finishes, result pages replace the live view: a run summary,
 * then one page per image. Left/right arrows (in the SSH window) change
 * page; Ctrl+C quits and restores the text console.
 *
 * Use the model's "cpu time" line for timing while the view is on.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <signal.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <termios.h>
#include <poll.h>
#ifndef SIMVGA
#include <sys/ioctl.h>
#include <linux/input.h>
#endif
#include "vga.h"
#define VZ_TYPES_ONLY
#include "vizshm.h"

/* -------------------------------------------------------------- per model */
typedef struct {
    const char *name, *title;
    int delay_us;                 /* default viewing slow-down per output row (small models) */
    double hz;                    /* default redraw rate */
    const char *const *oplabel;   /* pipeline box labels, NULL = automatic */
} Profile;

static const char *const lenet_labels[] = { "C1", "S2", "C3", "S4", "F5", "F6", "OUT" };
static const Profile profiles[] = {
    { "lenet5",   "LeNet-5  MNIST",        20000, 5, lenet_labels },
    { "cnnv0",    "CNN v0  MNIST",         20000, 5, NULL },
    { "minivgg",  "Mini-VGG  CIFAR-100",   0,      5, NULL },
    { "resnet20", "ResNet-20  CIFAR-100",  0,      5, NULL },
};
static Profile prof;

/* ----------------------------------------------------------------- layout */
#define ARC_Y   10
#define STRIP_Y 14
#define PY      27
#define PS      112
#define PX_IN   4
#define PX_CH   124             /* channel grid, right of the input panel */
#define CH_W    192
#define PX_TH   212             /* result column (top-5 / digit bars) */
#define CAP_Y   142
#define OPL_Y   154
#define COL_Y   165
#define PH_R    316             /* current image at 2x, bottom-right corner */
#define PH_B    236
#define ST_W    240             /* status text width, left of the image */

/* ------------------------------------------------------------------ state */
static VzHdr *H;
static const VzOp *O;
static int nops, digits;
static char **labels;
static double macs[VZ_MAXOPS], cum[VZ_MAXOPS + 1];
static int arc_src[VZ_MAXOPS];           /* for ADD ops: op the shortcut comes from */

static int st_img = -2, st_op = -2, st_res = 0;
static double t_img;
static int paused;
static double t_paused;                 /* when the current pause began */
static int th_done, th_cols, th_tile;

static pid_t child;
static char shm_path[64];

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static float *B(int i) { return (float *)((char *)H + H->buf_off[i]); }
static const unsigned char *raw_img(void) { return (const unsigned char *)H + H->img_off; }
static int spatial(int t) { return t == VZ_CONV || t == VZ_MAXPOOL || t == VZ_ADD; }
static void draw_image(int x0, int y0, int sc, const unsigned char *r);

/* ------------------------------------------------------------ small parts */
static void range(const float *v, long n, float *lo, float *hi)
{
    long i;
    *lo = 0.0f;
    *hi = 1e-6f;
    for (i = 0; i < n; i++) {
        if (v[i] < *lo) *lo = v[i];
        if (v[i] > *hi) *hi = v[i];
    }
}

/* n values as a square grid of cells inside w x h */
static void draw_vector(int x, int y, int w, int h, const float *v, int n)
{
    int cols = (int)ceil(sqrt((double)n)), rows = (n + cols - 1) / cols;
    int cell = w / cols < h / rows ? w / cols : h / rows, i;
    float lo, hi;
    if (cell < 1) cell = 1;
    range(v, n, &lo, &hi);
    x += (w - cols * cell) / 2;
    y += (h - rows * cell) / 2;
    for (i = 0; i < n; i++)
        fill(x + (i % cols) * cell, y + (i / cols) * cell, cell, cell, heat(v[i], lo, hi));
}

/* one channel (h x h) at scale sc, rows [0, nrows) */
static void draw_map(int x, int y, int sc, const float *v, int h, int nrows, float lo, float hi)
{
    int r, c;
    for (r = 0; r < nrows; r++)
        for (c = 0; c < h; c++)
            fill(x + c * sc, y + r * sc, sc, sc, heat(v[r * h + c], lo, hi));
}

static void draw_thumb(const VzOp *o, int ch)
{
    int ho = o->hout, x, y;
    int tx = PX_CH + (ch % th_cols) * (th_tile + 1), ty = PY + (ch / th_cols) * (th_tile + 1);
    const float *v = B(o->out) + (long)ch * ho * ho;
    float lo, hi;
    range(v, (long)ho * ho, &lo, &hi);
    for (y = 0; y < th_tile; y++)
        for (x = 0; x < th_tile; x++)
            fb[(ty + y) * VW + tx + x] = heat(v[(y * ho / th_tile) * ho + x * ho / th_tile], lo, hi);
    fill(tx, ty, 1, th_tile, fb[ty * VW + tx]);          /* marks rows dirty */
}

/* -------------------------------------------------------------- pipeline */
static void op_label(int i, char *s, int n)
{
    const VzOp *o = &O[i];
    if (prof.oplabel) { snprintf(s, n, "%s", prof.oplabel[i]); return; }
    switch (o->type) {
    case VZ_CONV:    snprintf(s, n, o->k == 1 ? "1x1" : "%d", o->cout); break;
    case VZ_MAXPOOL: snprintf(s, n, "mp"); break;
    case VZ_ADD:     snprintf(s, n, "+"); break;
    case VZ_GAP:     snprintf(s, n, "gap"); break;
    default:         snprintf(s, n, "fc"); break;
    }
}

static int box_w(void) { int w = 312 / nops; return w > 44 ? 44 : w; }
static int box_x(int i) { return 4 + (312 - box_w() * nops) / 2 + i * box_w(); }

static void draw_pipeline(int cur)
{
    int i, bw = box_w(), c;
    char s[8];

    fill(0, ARC_Y, VW, STRIP_Y + 9 - ARC_Y, C_BG);
    for (i = 0; i < nops; i++) {
        const VzOp *o = &O[i];
        if (i < cur)       c = C_GREEN;
        else if (i == cur) c = C_YELLOW;
        else if (o->type == VZ_CONV) c = o->k == 1 ? C_BLUE : C_DIM;
        else               c = C_FRAME;
        fill(box_x(i), STRIP_Y, bw - 1, 9, c);
        op_label(i, s, sizeof s);
        if ((int)strlen(s) * 8 <= bw - 2)
            text(box_x(i) + (bw - 1 - (int)strlen(s) * 8) / 2, STRIP_Y + 1, s,
                 i <= cur ? C_BG : C_TEXT);
    }
    /* residual connections: arc from where the shortcut leaves to the add */
    for (i = 0; i < nops; i++) {
        int xs, xe, y, k = 0;
        if (O[i].type != VZ_ADD)
            continue;
        xs = arc_src[i] < 0 ? 2 : box_x(arc_src[i]) + bw / 2;
        xe = box_x(i) + bw / 2;
        y = ARC_Y + ((k++ + i) & 1) * 2;
        c = i < cur ? C_DGREEN : (arc_src[i] < cur && cur <= i) ? C_YELLOW : C_DIM;
        fill(xs, y, xe - xs + 1, 1, c);
        fill(xs, y, 1, STRIP_Y - y, c);
        fill(xe, y, 1, STRIP_Y - y, c);
    }
}

static int producer(int b, int before)
{
    int k;
    for (k = before - 1; k >= 0; k--)
        if (O[k].out == b)
            return k;
    return -1;
}

static void find_arcs(void)
{
    int i, a, b, s;
    for (i = 0; i < nops; i++) {
        arc_src[i] = -1;
        if (O[i].type != VZ_ADD)
            continue;
        a = producer(O[i].in, i);
        b = producer(O[i].in2, i);
        s = a < b ? a : b;                         /* the earlier one is the shortcut */
        if (s >= 0 && O[s].type == VZ_CONV && O[s].k == 1)
            s = producer(O[s].in, s);              /* projection: start at the block input */
        arc_src[i] = s;
    }
}

/* ---------------------------------------------------------------- panels */
static void panel_geo(int h, int *sc, int *off)
{
    *sc = PS / h;
    if (*sc < 1) *sc = 1;
    *off = (PS - *sc * h) / 2;
}

static void draw_input(int i)
{
    const VzOp *o = &O[i];
    int x, in_sc, in_off;

    fill(PX_IN, PY, PS, PS, C_PANEL);
    if (i == 0 && H->in_c == 3) {                  /* the colour image itself */
        panel_geo(o->hin, &in_sc, &in_off);
        draw_image(PX_IN + in_off, PY + in_off, in_sc, raw_img());
        textf(PX_IN, CAP_Y, 116, C_DIM, "input %dx%d", H->in_h, H->in_h);
    } else if (spatial(o->type) || o->type == VZ_GAP) {
        /* mean over the input channels */
        int hin = o->hin, cin = o->type == VZ_ADD ? o->cout : o->cin, c;
        long hw = (long)hin * hin;
        const float *v = B(o->in);
        static float m[64 * 64];
        float lo, hi;
        for (x = 0; x < hw; x++) {
            float s = 0.0f;
            for (c = 0; c < cin; c++)
                s += v[c * hw + x];
            m[x] = s / cin;
        }
        range(m, hw, &lo, &hi);
        panel_geo(hin, &in_sc, &in_off);
        draw_map(PX_IN + in_off, PY + in_off, in_sc, m, hin, hin, lo, hi);
        if (cin == 1) textf(PX_IN, CAP_Y, 116, C_DIM, "in %dx%d", hin, hin);
        else          textf(PX_IN, CAP_Y, 116, C_DIM, "in avg %dch", cin);
    } else {                                       /* FC: input vector */
        draw_vector(PX_IN, PY, PS, PS, B(o->in), o->cin);
        textf(PX_IN, CAP_Y, 116, C_DIM, "in %d", o->cin);
    }
    fill(PX_IN, PY, 1, PS, fb[PY * VW + PX_IN]);   /* mark rows dirty */
}

static void op_start(int i)
{
    const VzOp *o = &O[i];
    int rows;

    draw_pipeline(i);
    draw_input(i);
    fill(PX_CH, PY, CH_W, PS, C_PANEL);
    fill(PX_CH, CAP_Y, CH_W, 8, C_BG);
    if (spatial(o->type)) {
        th_cols = (int)ceil(sqrt(o->cout * (double)CH_W / PS));
        rows = (o->cout + th_cols - 1) / th_cols;
        th_tile = (CH_W / th_cols < PS / rows ? CH_W / th_cols : PS / rows) - 1;
        if (th_tile < 1) th_tile = 1;
    }
    th_done = 0;
}

/* channel grid; returns the fraction of this op done */
static double op_progress(int i)
{
    const VzOp *o = &O[i];
    int ho = o->hout, cout = o->cout;

    if (o->type == VZ_CONV) {                      /* finished channels -> tiles */
        int done = (H->oc * ho + H->oy + 1) / ho;
        if (done > cout) done = cout;
        while (th_done < done)
            draw_thumb(o, th_done++);
        textf(PX_CH, CAP_Y, CH_W, C_DIM, "out %d/%d ch  %dx%d", th_done, cout, ho, ho);
        return (H->oc * ho + H->oy + 1.0) / ((double)cout * ho);
    }
    if (spatial(o->type)) {                        /* pool / add: no row hooks */
        for (th_done = 0; th_done < cout; th_done++)
            draw_thumb(o, th_done);
        textf(PX_CH, CAP_Y, CH_W, C_DIM, "out %d ch  %dx%d", cout, ho, ho);
        return 0.5;
    }
    draw_vector(PX_CH, PY, CH_W, PS, B(o->out), cout);   /* gap / fc */
    textf(PX_CH, CAP_Y, CH_W, C_DIM, "out %d", cout);
    return 0.5;
}

/* ---------------------------------------------------------------- status */
static void op_text(int i)
{
    const VzOp *o = &O[i];
    char s[48];
    switch (o->type) {
    case VZ_CONV:
        snprintf(s, sizeof s, "conv %d->%d %dx%d/%d %dx%d", o->cin, o->cout, o->k, o->k,
                 o->stride, o->hout, o->hout);
        break;
    case VZ_MAXPOOL: snprintf(s, sizeof s, "maxpool 2x2 %dx%d", o->hout, o->hout); break;
    case VZ_ADD:     snprintf(s, sizeof s, "residual add %dx%dx%d", o->cout, o->hout, o->hout); break;
    case VZ_GAP:     snprintf(s, sizeof s, "global avg pool %d", o->cout); break;
    default:         snprintf(s, sizeof s, "fully conn %d->%d", o->cin, o->cout); break;
    }
    textf(4, OPL_Y, ST_W, C_YELLOW, "%d/%d %s", i + 1, nops, s);
}

static void draw_status(int op, double frac, double t)
{
    double all = op < 0 ? 0.0 : (cum[op] + frac * macs[op]) / cum[nops];
    double el = (paused ? t_paused : t) - t_img;   /* frozen while paused */
    textf(4, COL_Y, 48, C_DIM, "layer");
    bar(52, COL_Y, ST_W - 48, 7, op < 0 ? 0.0 : frac, C_CYAN);
    textf(4, COL_Y + 9, 48, C_DIM, "image");
    bar(52, COL_Y + 9, ST_W - 48, 7, all, C_BLUE);
    if (all > 0.02)
        textf(4, COL_Y + 18, ST_W, C_TEXT, "img %d/%d  %.0fs of ~%.0fs", H->img + 1, H->img_total,
              el, el / all);
    else
        textf(4, COL_Y + 18, ST_W, C_TEXT, "img %d/%d  %.0fs", H->img + 1, H->img_total, el);
}

static void draw_label(void)
{
    textf(4, COL_Y + 27, ST_W, C_TEXT, "label: %s", labels[H->label]);
}

/* A colour image gets its own palette in entries 48-227 (median cut over
   its pixels), so it shows almost exactly, without dithering. pidx holds
   each pixel's palette entry. */
static unsigned char pidx[64 * 64], pix3[64 * 64][3];
static short ord[64 * 64];
static int cut_ch;

static int cmp_ch(const void *a, const void *b)
{
    return pix3[*(const short *)a][cut_ch] - pix3[*(const short *)b][cut_ch];
}

static void photo_palette(const unsigned char *raw)
{
    int n = H->in_h * H->in_h, i, k, nb = 1, best, bch = 0, lo[N_CUBE], hi[N_CUBE];
    unsigned char pal[N_CUBE][3];

    if (H->in_c != 3 || H->in_h > 64)
        return;
    for (i = 0; i < n; i++) {
        pix3[i][0] = raw[i]; pix3[i][1] = raw[n + i]; pix3[i][2] = raw[2 * n + i];
        ord[i] = i;
    }
    lo[0] = 0; hi[0] = n;
    while (nb < N_CUBE) {                          /* split the box with the widest spread */
        int bestr = 0;
        best = -1;
        for (k = 0; k < nb; k++) {
            int c, mn[3] = {255, 255, 255}, mx[3] = {0, 0, 0};
            if (hi[k] - lo[k] < 2) continue;
            for (i = lo[k]; i < hi[k]; i++)
                for (c = 0; c < 3; c++) {
                    if (pix3[ord[i]][c] < mn[c]) mn[c] = pix3[ord[i]][c];
                    if (pix3[ord[i]][c] > mx[c]) mx[c] = pix3[ord[i]][c];
                }
            for (c = 0; c < 3; c++)
                if (mx[c] - mn[c] > bestr) { bestr = mx[c] - mn[c]; best = k; bch = c; }
        }
        if (best < 0) break;                       /* every box is one colour */
        cut_ch = bch;
        qsort(ord + lo[best], hi[best] - lo[best], sizeof(short), cmp_ch);
        lo[nb] = (lo[best] + hi[best]) / 2;
        hi[nb] = hi[best];
        hi[best] = lo[nb];
        nb++;
    }
    for (k = 0; k < nb; k++) {                     /* box average = palette colour */
        long s[3] = {0, 0, 0};
        int c, cnt = hi[k] - lo[k];
        for (i = lo[k]; i < hi[k]; i++) {
            pidx[ord[i]] = C_CUBE0 + k;
            for (c = 0; c < 3; c++) s[c] += pix3[ord[i]][c];
        }
        for (c = 0; c < 3; c++) pal[k][c] = s[c] / cnt;
    }
    vga_colors(C_CUBE0, nb, pal);
}

/* the image whose palette is loaded (or a grey one), at integer scale */
static void draw_image(int x0, int y0, int sc, const unsigned char *r)
{
    int h = H->in_h, x, y, p;
    for (y = 0; y < h * sc; y++)
        for (x = 0; x < h * sc; x++) {
            p = (y / sc) * h + x / sc;
            fb[(y0 + y) * VW + x0 + x] = H->in_c == 3 ? pidx[p] : C_GRAY0 + r[p] * (N_GRAY - 1) / 255;
        }
    fill(x0, y0, 1, h * sc, fb[y0 * VW + x0]);      /* marks rows dirty */
}

/* the image being classified, kept on screen for the whole run */
static void draw_photo(void)
{
    int s = 2 * H->in_h, x = PH_R - s, y = PH_B - s;
    if (H->in_h > 32)
        return;
    photo_palette(raw_img());
    frame(x - 1, y - 1, s + 2, s + 2, C_DIM);
    draw_image(x, y, 2, raw_img());
}

/* softmax of n logits; the 5 most likely classes, best first */
static void top5(const float *z, int n, int *idx, float *pk)
{
    float mx = z[0], sum = 0.0f, p[VZ_MAXCLS];
    int j, k, m, best;
    for (j = 1; j < n; j++) if (z[j] > mx) mx = z[j];
    for (j = 0; j < n; j++) { p[j] = expf(z[j] - mx); sum += p[j]; }
    for (k = 0; k < 5; k++) {
        best = -1;
        for (j = 0; j < n; j++) {
            for (m = 0; m < k && idx[m] != j; m++)
                ;
            if (m == k && (best < 0 || p[j] > p[best]))
                best = j;
        }
        idx[k] = best;
        pk[k] = best >= 0 ? p[best] / sum : 0.0f;
    }
}

/* after each image: its prediction and the running accuracy (details on the result pages) */
static void draw_result(void)
{
    textf(4, COL_Y + 36, ST_W, H->res_pred == H->res_label ? C_GREEN : C_RED, "last: %s %s",
          labels[H->res_pred], H->res_pred == H->res_label ? "ok" : "wrong");
    textf(4, COL_Y + 45, ST_W, C_DIM, "acc %d/%d  %.0f%%", H->n_correct, H->n_done,
          100.0 * H->n_correct / H->n_done);
}

/* ------------------------------------------------------------------ keys */
/* Keys come from the 486's own keyboard (input event device, grabbed so the
   console underneath doesn't see them) and from the terminal viz runs in. */
enum { K_NONE, K_LEFT, K_RIGHT, K_QUIT, K_PAUSE };
static struct termios tio_saved;
static int tio_raw, kbd_fd = -1;
#ifndef SIMVGA
static int ctrl_down;
#endif

static void keys_open(void)
{
    struct termios t;
#ifndef SIMVGA
    unsigned long bits[KEY_MAX / (8 * sizeof(long)) + 1];
    char path[32];
    int i, fd;
#define HAS(k) (bits[(k) / (8 * sizeof(long))] >> ((k) % (8 * sizeof(long))) & 1)
    for (i = 0; i < 16 && kbd_fd < 0; i++) {
        snprintf(path, sizeof path, "/dev/input/event%d", i);
        if ((fd = open(path, O_RDONLY | O_NONBLOCK)) < 0)
            continue;
        memset(bits, 0, sizeof bits);
        if (ioctl(fd, EVIOCGBIT(EV_KEY, sizeof bits), bits) >= 0 && HAS(KEY_A) && HAS(KEY_LEFT) &&
            ioctl(fd, EVIOCGRAB, 1) == 0) {
            kbd_fd = fd;
            fprintf(stderr, "viz: 486 keyboard: %s\n", path);
        } else
            close(fd);
    }
    if (kbd_fd < 0)
        fprintf(stderr, "viz: no 486 keyboard device (needs CONFIG_INPUT_EVDEV), terminal keys only\n");
#endif
    if (isatty(0) && tcgetattr(0, &tio_saved) == 0) {
        t = tio_saved;
        t.c_lflag &= ~(ICANON | ECHO);             /* keys arrive at once; Ctrl+C still signals */
        t.c_cc[VMIN] = 1;
        t.c_cc[VTIME] = 0;
        tio_raw = tcsetattr(0, TCSANOW, &t) == 0;
    }
}

static void keys_close(void)
{
    if (kbd_fd >= 0) { close(kbd_fd); kbd_fd = -1; }  /* releases the grab */
    if (tio_raw) { tcsetattr(0, TCSANOW, &tio_saved); tio_raw = 0; }
}

/* wait up to ms milliseconds (-1: forever) for a key */
static int get_key(int ms)
{
    struct pollfd p[2];
    unsigned char b[16];
    int n = 0, i, j, k, key = K_NONE;

    if (kbd_fd >= 0) { p[n].fd = kbd_fd; p[n].events = POLLIN; n++; }
    if (tio_raw)     { p[n].fd = 0;      p[n].events = POLLIN; n++; }
    if (poll(p, n, ms) <= 0)
        return K_NONE;
    for (i = 0; i < n; i++) {
        if (!(p[i].revents & POLLIN))
            continue;
#ifndef SIMVGA
        if (p[i].fd == kbd_fd) {
            struct input_event ev[16];
            int m = read(kbd_fd, ev, sizeof ev) / (int)sizeof ev[0];
            for (k = 0; k < m; k++) {
                if (ev[k].type != EV_KEY)
                    continue;
                if (ev[k].code == KEY_LEFTCTRL || ev[k].code == KEY_RIGHTCTRL)
                    ctrl_down = ev[k].value != 0;
                else if (ev[k].value) {            /* press or auto-repeat */
                    if (ev[k].code == KEY_C && ctrl_down) key = K_QUIT;
                    else if (ev[k].code == KEY_LEFT)  key = K_LEFT;
                    else if (ev[k].code == KEY_RIGHT) key = K_RIGHT;
                    else if (ev[k].code == KEY_SPACE && ev[k].value == 1) key = K_PAUSE;
                }
            }
            continue;
        }
#endif
        k = read(0, b, sizeof b);                  /* terminal: ESC [ C / ESC [ D, space */
        for (j = 0; j < k; j++)
            if (b[j] == ' ')
                key = K_PAUSE;
        for (j = 0; j + 2 < k; j++)
            if (b[j] == 27 && b[j + 1] == '[') {
                if (b[j + 2] == 'C') key = K_RIGHT;
                if (b[j + 2] == 'D') key = K_LEFT;
            }
    }
    return key;
}

/* ------------------------------------------------------------ result pages */
static double t_run0, t_run1;

static VzRec *rec(int i) { return (VzRec *)((char *)H + H->rec_off + (long)i * H->rec_size); }
static const float *rec_logits(int i) { return (const float *)(rec(i) + 1); }
static const unsigned char *rec_img(int i) { return (const unsigned char *)(rec_logits(i) + H->ncls); }
static int n_recs(void) { return H->n_done < H->nrec ? H->n_done : H->nrec; }

static void page_frame(int page, int npages)
{
    memset(fb, C_BG, sizeof(fb));
    fill(0, 0, VW, VH, C_BG);
    text(4, 1, prof.title, C_TEXT);
    {
        char s[32];
        snprintf(s, sizeof s, "page %d/%d", page + 1, npages);
        text(VW - 4 - 8 * (int)strlen(s), 1, s, C_DIM);
    }
    fill(4, 10, 312, 1, C_FRAME);
    fill(4, VH - 12, 312, 1, C_FRAME);
    text(4, VH - 9, "<- -> page    Ctrl+C quit", C_DIM);
}

static void page_summary(int npages)
{
    int n = n_recs(), i, ok = 0, cols, x, y, k, sc, h = H->in_h;
    double cpu = 0, wall = 0, run = t_run1 - t_run0;
    for (i = 0; i < n; i++) {
        cpu += rec(i)->cpu;
        wall += rec(i)->wall;
        ok += rec(i)->pred == rec(i)->label;
    }
    page_frame(0, npages);
    vga_cube();                                    /* many images share the fixed palette */
    text(4, 14, "run summary", C_YELLOW);
    if (n == 0) {
        text(4, 30, "no images finished", C_RED);
        return;
    }
    textf(4, 28, 0, C_TEXT, "images     %d", n);
    textf(4, 38, 0, C_TEXT, "accuracy   %d/%d  %.1f%%", ok, n, 100.0 * ok / n);
    textf(4, 48, 0, C_TEXT, "cpu time   %.2f s/image", cpu / n);
    textf(4, 58, 0, C_DIM,  "wall time  %.2f s/image", wall / n);
    textf(4, 68, 0, C_DIM,  "work       %.2fM MAC/image", cum[nops] / 1e6);
    textf(4, 78, 0, C_DIM,  "speed      %.3fM MAC/s (cpu)", cum[nops] * n / cpu / 1e6);
    textf(4, 88, 0, C_DIM,  "whole run  %dm%02ds", (int)run / 60, (int)run % 60);

    /* every image, half size, green = correct, red = wrong */
    sc = h / 16 > 1 ? h / 16 : 2;                      /* sample step */
    cols = 312 / (h / sc + 3);
    for (k = 0; k < n && 102 + (k / cols + 1) * (h / sc + 3) < VH - 14; k++) {
        const unsigned char *r = rec_img(k);
        int s = h / sc, x0 = 4 + (k % cols) * (s + 3), y0 = 102 + (k / cols) * (s + 3), p;
        frame(x0, y0, s + 2, s + 2, rec(k)->pred == rec(k)->label ? C_GREEN : C_RED);
        for (y = 0; y < s; y++)
            for (x = 0; x < s; x++) {
                p = y * sc * h + x * sc;
                px(x0 + 1 + x, y0 + 1 + y, H->in_c == 3 ?
                   rgb_dither(r[p], r[h * h + p], r[2 * h * h + p], x, y) :
                   C_GRAY0 + r[p] * (N_GRAY - 1) / 255);
            }
    }
    if (k < n)
        textf(200, 14, 0, C_DIM, "(first %d shown)", k);
}

static void page_image(int i, int npages)
{
    const VzRec *r = rec(i);
    int idx[5], k, sc = 128 / H->in_h, x = 4 + 128 + 8, ok = r->pred == r->label;
    float pk[5];

    page_frame(i + 1, npages);
    photo_palette(rec_img(i));
    frame(3, 13, H->in_h * sc + 2, H->in_h * sc + 2, ok ? C_GREEN : C_RED);
    draw_image(4, 14, sc, rec_img(i));
    textf(x, 14, 0, C_YELLOW, "image %d of %d", i + 1, n_recs());
    textf(x, 28, 0, C_TEXT, "label %s", labels[r->label]);
    textf(x, 38, 0, ok ? C_GREEN : C_RED, "pred  %s", labels[r->pred]);
    textf(x, 48, 0, C_DIM,  "test  #%d", r->index);
    textf(x, 62, 0, C_TEXT, "cpu   %.2f s", r->cpu);
    textf(x, 72, 0, C_DIM,  "wall  %.2f s", r->wall);
    top5(rec_logits(i), H->ncls, idx, pk);
    text(x, 88, "top-5", C_DIM);
    for (k = 0; k < 5 && k < H->ncls; k++) {
        int y = 100 + k * 12;
        bar(x, y, 40, 8, pk[k], idx[k] == r->label ? C_GREEN : k == 0 ? C_RED : C_BLUE);
        textf(x + 44, y, VW - 4 - x - 44, k == 0 ? C_TEXT : C_DIM, "%3.0f%% %s",
              100.0 * pk[k], labels[idx[k]]);
    }
}

/* browse the result pages until Ctrl+C */
static void quit(int s);
static void pages(void)
{
    int npages = 1 + n_recs(), page = 0, key;

    fprintf(stderr, "viz: result pages: left/right arrows to browse, Ctrl+C to quit\n");
    for (;;) {
        if (page == 0) page_summary(npages);
        else           page_image(page - 1, npages);
        vga_flush();
#ifdef SIMVGA
        if (getenv("SIMDIR")) {
            char fn[256];
            snprintf(fn, sizeof fn, "%s/page%02d.ppm", getenv("SIMDIR"), page);
            vga_snapshot(fn);
        }
#endif
        key = get_key(-1);
        if (key == K_QUIT) quit(0);
        if (key == K_RIGHT && page < npages - 1) page++;
        if (key == K_LEFT && page > 0) page--;
    }
}

/* one redraw */
static void redraw(void)
{
    double t = now(), frac = 0.0;
    int img = H->img, op = H->op_cur;

    if (img != st_img && img >= 0) {
        st_img = img;
        t_img = t;
        st_op = -2;
        draw_label();
        draw_photo();
    }
    if (op >= 0 && op < nops) {
        if (op != st_op) {
            st_op = op;
            op_start(op);
            op_text(op);
        }
        frac = op_progress(op);
    }
    if (H->res_seq != st_res) {
        st_res = H->res_seq;
        draw_result();
    }
    if (img >= 0)
        draw_status(op, frac, t);
}

/* ------------------------------------------------------------------ setup */
static char **load_labels(const char *fn, int n)
{
    char **l = calloc(n, sizeof(char *)), line[64];
    FILE *f = fn ? fopen(fn, "r") : NULL;
    int i = 0;
    if (f) {
        while (i < n && fgets(line, sizeof line, f)) {
            line[strcspn(line, "\r\n")] = 0;
            if (*line)
                l[i++] = strdup(line);
        }
        fclose(f);
    }
    if (i == 0 && n == 10)
        digits = 1;
    for (; i < n; i++) {
        snprintf(line, sizeof line, digits ? "%d" : "#%d", i);
        l[i] = strdup(line);
    }
    return l;
}

static int attach(void)
{
    struct stat sb;
    int fd = open(shm_path, O_RDWR);
    VzHdr *h;
    uint32_t size;

    if (fd < 0)
        return 0;
    if (fstat(fd, &sb) < 0 || sb.st_size < (off_t)sizeof(VzHdr)) { close(fd); return 0; }
    h = mmap(NULL, sizeof(VzHdr), PROT_READ, MAP_SHARED, fd, 0);
    if (h == MAP_FAILED) { close(fd); return 0; }
    if (h->magic != VZ_MAGIC || !h->ready) { munmap(h, sizeof(VzHdr)); close(fd); return 0; }
    size = h->size;
    munmap(h, sizeof(VzHdr));
    H = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    return H != MAP_FAILED;
}

static int child_status = -1;           /* set once the model has exited */

static void quit(int s)
{
    (void)s;
    if (child_status < 0 && child > 0) {
        kill(child, SIGTERM);
        if (paused)
            kill(child, SIGCONT);              /* a stopped process can't act on SIGTERM */
    }
    keys_close();
    vga_close();
    unlink(shm_path);
    _exit(child_status < 0 ? 130 : WIFEXITED(child_status) ? WEXITSTATUS(child_status) : 1);
}

static void usage(void)
{
    fprintf(stderr, "usage: viz [-r HZ] [-d US] [-w SEC] [-l LABELS.TXT] program [args...]\n");
    exit(2);
}

int main(int argc, char **argv)
{
    double hz = 0.0, t, t0;
    int a = 1, delay = -1, hold = -1, st = 0, i, done = 0, gfx;
    const char *lfile = NULL;

    for (; a < argc && argv[a][0] == '-'; a++) {
        if (a + 1 >= argc) usage();
        if (!strcmp(argv[a], "-r"))      hz = atof(argv[++a]);
        else if (!strcmp(argv[a], "-d")) delay = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-w")) hold = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-l")) lfile = argv[++a];
        else usage();
    }
    if (a >= argc || hz < 0) usage();

    snprintf(shm_path, sizeof shm_path, "%s/viz.%d", getenv("SIMDIR") ? getenv("SIMDIR") : "/tmp", (int)getpid());
    unlink(shm_path);
    setenv("VIZ_SHM", shm_path, 1);
    child = fork();
    if (child < 0) { perror("viz: fork"); return 1; }
    if (child == 0) {
        execvp(argv[a], argv + a);
        perror("viz: exec");
        _exit(127);
    }
    signal(SIGINT, quit);
    signal(SIGTERM, quit);
    signal(SIGHUP, quit);
    signal(SIGPIPE, SIG_IGN);

    /* wait for the model to publish its layout */
    while (!attach()) {
        if (waitpid(child, &st, WNOHANG) == child) {
            fprintf(stderr, "viz: %s exited without attaching (no viz hooks?)\n", argv[a]);
            unlink(shm_path);
            return 1;
        }
        usleep(20000);
    }
    if (H->version != VZ_VERSION) {
        fprintf(stderr, "viz: %s uses another vizshm.h version, rebuild it\n", argv[a]);
        kill(child, SIGTERM);
        unlink(shm_path);
        return 1;
    }
    t_run0 = now();
    O = H->op;
    nops = H->nops;
    prof.name = prof.title = H->name;
    for (i = 0; i < (int)(sizeof profiles / sizeof profiles[0]); i++)
        if (!strcmp(H->name, profiles[i].name))
            prof = profiles[i];
    if (hz <= 0)
        hz = prof.hz > 0 ? prof.hz : 5.0;
    if (delay >= 0)
        H->delay_us = delay;
    else if (prof.delay_us && !H->delay_us)
        H->delay_us = prof.delay_us;
    if (!lfile && access("LABELS.TXT", R_OK) == 0)
        lfile = "LABELS.TXT";
    labels = load_labels(lfile, H->ncls);
    for (i = 0; i < nops; i++) {
        const VzOp *o = &O[i];
        macs[i] = o->type == VZ_CONV ? (double)o->cout * o->hout * o->hout * o->cin * o->k * o->k :
                  o->type == VZ_FC ? (double)o->cin * o->cout :
                  (double)o->cout * o->hin * o->hin;
        cum[i + 1] = cum[i] + macs[i];
    }
    find_arcs();
    H->attached = 1;

    keys_open();
    gfx = vga_open();
    if (!gfx)
        fprintf(stderr, "viz: no graphics, just waiting for the model\n");
    else {
        text(4, 1, prof.title, C_TEXT);
        text(VW - 4 - 8 * 8, 1, "486DX-33", C_DIM);
        draw_pipeline(-1);
        vga_flush();
    }

    /* main loop */
    while (!done) {
        t = t0 = now();
        if (waitpid(child, &st, WNOHANG) == child) {
            done = 1;
            child_status = st;
            t_run1 = now();
        }
        if (gfx) {
            redraw();
            if (done) {
                draw_pipeline(nops);
                bar(52, COL_Y, ST_W - 48, 7, 1.0, C_CYAN);
                bar(52, COL_Y + 9, ST_W - 48, 7, 1.0, C_BLUE);
                fill(4, OPL_Y, ST_W, 8, C_BG);
                text(4, OPL_Y, H->finished ? "done" : "model stopped", H->finished ? C_GREEN : C_RED);
            }
            vga_flush();
#ifdef SIMVGA
            {
                static int nf;
                char fn[256];
                if (getenv("SIMDIR") && nf < 5000) {
                    snprintf(fn, sizeof fn, "%s/f%04d.ppm", getenv("SIMDIR"), nf++);
                    vga_snapshot(fn);
                }
            }
#endif
        }
        while (!done && (t = 1.0 / hz - (now() - t0)) > 0) {   /* wait, watching keys */
            int key = get_key((int)(t * 1000) + 1);
            if (key == K_QUIT)
                quit(0);
            if (key == K_PAUSE) {                  /* stop / continue the model */
                paused = !paused;
                kill(child, paused ? SIGSTOP : SIGCONT);
                if (paused)
                    t_paused = now();
                else {                             /* leave the pause out of the clocks */
                    t_img += now() - t_paused;
                    t_run0 += now() - t_paused;
                }
                if (gfx) {
                    fill(180, 0, 48, 9, C_BG);
                    if (paused)
                        text(180, 1, "PAUSED", C_RED);
                    vga_flush();
                }
            }
        }
    }
    if (gfx) {
        if (hold >= 0)
            sleep(hold);
        else {
            pages();                           /* until Ctrl+C: quit() restores and exits */
        }
        vga_close();
    }
    keys_close();
    unlink(shm_path);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
}
