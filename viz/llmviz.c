/*
 * llmviz.c - live text-mode view of an LLM (tsrun) running on the 486.
 *
 * Starts the model as a child with LLMVIZ_SHM set (llmshm.h) and redraws every
 * 1/HZ seconds in VGA text mode, 80x50 with the BIOS 8x8 font:
 *   top     the stages of one token (embedding, attention and MLP of each
 *           layer, final norm, output layer, pick) with the current one lit,
 *           the token counter, CPU times and RAM figures
 *   middle  the text so far: prompt in white, generated text in yellow, every
 *           other token a shade darker so the token boundaries show; the
 *           token being fed through the model is highlighted
 *   right   RAM bar, bottom up: the model's own memory, the part of its weights
 *           file that is in RAM (mincore), other cache, other use, free
 *
 *   ssh -t cyberstar 'cd /data/chat/distill_L2r32 && /data/bin/llmviz ./chatrun -i'
 *
 * Usage: llmviz [-r HZ] program [args...]
 * Conversation (chatrun -i): when the model waits for you, type on the 486
 * keyboard or in the terminal; Enter sends the line to the model's stdin, an
 * empty line ends the conversation. While the model works, Space (either
 * keyboard) pauses and resumes it; it is stopped, so its CPU clock stops too.
 * Ctrl+C quits, restores the console and prints the results: tokens
 * generated, CPU time per token, peak RAM.
 * All times are the model's own CPU time.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <unistd.h>
#include <fcntl.h>
#include <signal.h>
#include <poll.h>
#include <termios.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <sys/ioctl.h>
#ifndef SIMVGA
#include <linux/input.h>
#endif
#include "vga.h"
#define LZ_TYPES_ONLY
#include "llmshm.h"

enum { BLACK, BLUE, GREEN, CYAN, RED, MAGENTA, BROWN, LGRAY,
       DGRAY, LBLUE, LGREEN, LCYAN, LRED, LMAGENTA, YELLOW, WHITE };
#define A(fg, bg) ((fg) | (bg) << 4)

/* layout */
#define CON_W 73                /* text: columns 0-72, rows 5-48; input line 49 */
#define CON_Y 5
#define CON_H 44
#define IN_Y  49
#define BAR_X 75                /* RAM bar: columns 75-78, rows 5-49 */
#define BAR_W 4
#define BAR_Y 5
#define BAR_H 45

static LzHdr *H;
static pid_t child;
static clockid_t cpu_clk;
static int have_clk, paused, done, frame_no;
static volatile sig_atomic_t quit_req;
static char shm_path[64];
static int to_model = -1;                      /* the model's stdin */
static char inbuf[256];                        /* the line being typed */
static int inlen;

/* ------------------------------------------------------------ screen */
static unsigned short *vt;                     /* VGA text memory */
static unsigned short sh[TW * TH], on[TW * TH]; /* wanted / currently shown */

static void put(int x, int y, int ch, int attr)
{
    if ((unsigned)x < TW && (unsigned)y < TH)
        sh[y * TW + x] = (unsigned char)ch | attr << 8;
}

static void puts_at(int x, int y, const char *s, int attr)
{
    for (; *s; s++, x++)
        put(x, y, *s, attr);
}

/* clear w cells at x, then print */
static void printf_at(int x, int y, int w, int attr, const char *fmt, ...)
    __attribute__((format(printf, 5, 6)));
static void printf_at(int x, int y, int w, int attr, const char *fmt, ...)
{
    char s[100];
    va_list ap;
    int i;
    va_start(ap, fmt);
    vsnprintf(s, sizeof s, fmt, ap);
    va_end(ap);
    for (i = 0; i < w; i++)
        put(x + i, y, ' ', A(LGRAY, BLACK));
    if (w > 0 && (int)strlen(s) > w)
        s[w] = 0;
    puts_at(x, y, s, attr);
}

static void flush(void)
{
    int i;
    for (i = 0; i < TW * TH; i++)
        if (sh[i] != on[i])
            vt[i] = on[i] = sh[i];
}

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* ------------------------------------------------------------ stages */
#define MAXST 80
static char st_name[MAXST][8];
static int st_x[MAXST], nst;

static void stages_init(void)
{
    int L = H->n_layer, l, x = 1;
    nst = 0;
    snprintf(st_name[nst++], 8, "EMB");
    for (l = 0; l < L && nst + 4 < MAXST; l++) {
        snprintf(st_name[nst++], 8, "A%d", l % 100);
        snprintf(st_name[nst++], 8, "M%d", l % 100);
    }
    snprintf(st_name[nst++], 8, "NRM");
    snprintf(st_name[nst++], 8, "OUT");
    snprintf(st_name[nst++], 8, "PICK");
    for (l = 0; l < nst; l++) {
        st_x[l] = x;
        x += strlen(st_name[l]) + 1;
    }
}

static void draw_stages(void)
{
    int cur = done ? -1 : H->stage, skip = H->in_prompt ? nst - 3 : nst, k, a;
    for (k = 0; k < nst; k++) {
        if (k == cur)
            a = A(BLACK, YELLOW);
        else if (k >= skip)
            a = A(DGRAY, BLACK);               /* prompt tokens stop after the last layer */
        else if (cur >= 0 && k < cur)
            a = A(LGREEN, BLACK);
        else
            a = A(LGRAY, BLACK);
        puts_at(st_x[k], 1, st_name[k], a);
    }
}

/* ------------------------------------------------------------ text */
static unsigned char dch[LZ_TEXT], dat[LZ_TEXT];
static short dtok[LZ_TEXT];
static int dbyte[LZ_TEXT];                     /* text byte each screen character came from */
static int nd, conv, tokidx = -1, lastkind = -1;
static int ln_s[LZ_TEXT], ln_e[LZ_TEXT], nln;

static int kind_attr(int k)
{
    return k & 2 ? (k & 1 ? A(BROWN, BLACK) : A(YELLOW, BLACK))
                 : (k & 1 ? A(LGRAY, BLACK) : A(WHITE, BLACK));
}

static void push(int ch, int k, int off)
{
    if (nd < LZ_TEXT) {
        dbyte[nd] = off;
        dch[nd] = ch;
        dat[nd] = kind_attr(k);
        dtok[nd] = tokidx;
        nd++;
    }
}

static void note_kind(int i)               /* a new token starts where the kind changes */
{
    if (H->kind[i] != lastkind) {
        lastkind = H->kind[i];
        tokidx++;
    }
}

/* turn newly printed bytes (UTF-8) into screen characters */
static void convert(void)
{
    int n = H->text_len, b, len, cp, j, k, o;
    while (conv < n) {
        o = conv;
        b = H->text[conv];
        k = H->kind[conv];
        if (b < 0x80) {
            note_kind(conv++);
            if (b == '\n' || (b >= 32 && b < 127))
                push(b, k, o);
            continue;
        }
        len = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1;
        if (conv + len > n)
            break;                             /* rest of the character not printed yet */
        cp = len == 1 ? '?' : b & (0x3F >> (len - 1));
        for (j = 0; j < len; j++) {
            if (j) cp = cp << 6 | (H->text[conv] & 0x3F);
            note_kind(conv++);
        }
        if (cp == 0x2018 || cp == 0x2019) push('\'', k, o);
        else if (cp == 0x201C || cp == 0x201D) push('"', k, o);
        else if (cp == 0x2013 || cp == 0x2014) push('-', k, o);
        else if (cp == 0x2026) { push('.', k, o); push('.', k, o); push('.', k, o); }
        else push('?', k, o);
    }
}

/* word wrap into CON_W columns */
static void wrap(void)
{
    int s = 0, i = 0, sp;
    nln = 0;
    while (i <= nd && nln < LZ_TEXT) {
        if (i == nd || dch[i] == '\n') {
            ln_s[nln] = s; ln_e[nln++] = i;
            s = ++i;
            continue;
        }
        if (i - s == CON_W) {
            for (sp = i - 1; sp > s && dch[sp] != ' '; sp--)
                ;
            if (sp > s) { ln_s[nln] = s; ln_e[nln++] = sp; s = sp + 1; }
            else        { ln_s[nln] = s; ln_e[nln++] = i;  s = i; }
            continue;
        }
        i++;
    }
}

static int lit(int i)                           /* is screen character i the token in the model? */
{
    if (done || H->waiting)
        return 0;
    if (H->hl1 > H->hl0)
        return dbyte[i] >= H->hl0 && dbyte[i] < H->hl1;
    return !H->chat && dtok[i] == H->pos;
}

static void draw_text(void)
{
    int first = nln > CON_H ? nln - CON_H : 0, r, i, x;
    for (r = 0; r < CON_H; r++) {
        int l = first + r;
        x = 0;
        if (l < nln)
            for (i = ln_s[l]; i < ln_e[l] && x < CON_W; i++, x++)
                put(x, CON_Y + r, dch[i], lit(i) ? A(BLACK, LCYAN) : dat[i]);
        for (; x < CON_W; x++)
            put(x, CON_Y + r, ' ', A(LGRAY, BLACK));
    }
    /* blinking cursor after the text while generating */
    if (!done && !H->waiting && nln > 0 && (frame_no & 1)) {
        int l = nln - 1 - first, c = ln_e[nln - 1] - ln_s[nln - 1];
        if (l >= 0 && l < CON_H && c < CON_W)
            put(c, CON_Y + l, '_', A(YELLOW, BLACK));
    }
    printf_at(0, IN_Y, CON_W, A(LGREEN, BLACK), "> ");
    if (!H->chat)
        puts_at(2, IN_Y, "prompt from PROMPT.BIN (conversation: chatrun -i)", A(DGRAY, BLACK));
    else if (done)
        puts_at(2, IN_Y, "conversation over - Ctrl+C for the results", A(DGRAY, BLACK));
    else if (H->waiting) {                      /* the line being typed, its end if too long */
        int w = CON_W - 3, st = inlen > w ? inlen - w : 0;
        for (i = st; i < inlen; i++)
            put(2 + i - st, IN_Y, inbuf[i], A(WHITE, BLACK));
        put(2 + inlen - st, IN_Y, frame_no & 1 ? '_' : ' ', A(LGREEN, BLACK));
        if (!inlen)
            puts_at(4, IN_Y, "type a message, Enter sends (empty line ends)", A(DGRAY, BLACK));
    } else
        puts_at(2, IN_Y, "the model is busy - Space pauses", A(DGRAY, BLACK));
}

/* ------------------------------------------------------------ RAM */
static const unsigned char *wmap;           /* the weights file, mapped but never touched */
static long wpages;
static unsigned char *wvec;
static double m_total, m_model, m_w, m_cache, m_other, m_free, w_size;
static double peak_hwm, peak_w;

static long field_kb(const char *buf, const char *key)
{
    const char *p = strstr(buf, key);
    return p ? atol(p + strlen(key)) : 0;
}

static int read_file(const char *path, char *buf, int n)
{
    int fd = open(path, O_RDONLY), k;
    if (fd < 0) return 0;
    k = read(fd, buf, n - 1);
    close(fd);
    buf[k > 0 ? k : 0] = 0;
    return k > 0;
}

static void weights_open(void)
{
    struct stat sb;
    int fd = open(H->model_file, O_RDONLY);
    void *p;
    if (fd < 0 || fstat(fd, &sb) < 0) { if (fd >= 0) close(fd); return; }
    p = mmap(NULL, sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return;
    wmap = p;
    w_size = sb.st_size / 1048576.0;
    wpages = (sb.st_size + 4095) / 4096;
    wvec = malloc(wpages);
}

static void sample_ram(void)
{
    char buf[2048], path[64];
    long i, res = 0;
    double hwm;
    if (wmap && mincore((void *)wmap, wpages * 4096, wvec) == 0)
        for (i = 0; i < wpages; i++)
            res += wvec[i] & 1;
    m_w = res * 4096 / 1048576.0;
    if (read_file("/proc/meminfo", buf, sizeof buf)) {
        m_total = field_kb(buf, "MemTotal:") / 1024.0;
        m_free = field_kb(buf, "MemFree:") / 1024.0;
        m_cache = (field_kb(buf, "Buffers:") + field_kb(buf, "\nCached:")) / 1024.0 - m_w;
        if (m_cache < 0) m_cache = 0;
    }
    snprintf(path, sizeof path, "/proc/%d/status", (int)child);
    if (!done && read_file(path, buf, sizeof buf)) {
        m_model = field_kb(buf, "RssAnon:") / 1024.0;
        hwm = field_kb(buf, "VmHWM:") / 1024.0;
        if (hwm > peak_hwm) peak_hwm = hwm;
    }
    if (m_w > peak_w) peak_w = m_w;
    m_other = m_total - m_free - m_cache - m_w - m_model;
    if (m_other < 0) m_other = 0;
}

static void draw_ram(void)
{
    static const int col[5] = { LRED, YELLOW, BLUE, DGRAY, BLACK };
    double seg[5] = { m_model, m_w, m_cache, m_other, m_free }, edge[5], v;
    int r, j, c[2], s, x;

    for (s = 0, v = 0; s < 5; s++)
        edge[s] = (v += seg[s]);
    for (r = 0; r < BAR_H; r++) {
        for (j = 0; j < 2; j++) {             /* lower and upper half of the cell */
            double at = ((BAR_H - 1 - r) * 2 + j + 0.5) / (2.0 * BAR_H) * (m_total > 0 ? m_total : 1);
            for (s = 0; s < 4 && at > edge[s]; s++)
                ;
            c[j] = col[s];
        }
        for (x = 0; x < BAR_W; x++)
            put(BAR_X + x, BAR_Y + r, 0xDC, A(c[0], c[1]));
        put(BAR_X - 1, BAR_Y + r, 0xB3, A(DGRAY, BLACK));
        put(BAR_X + BAR_W, BAR_Y + r, 0xB3, A(DGRAY, BLACK));
    }
    printf_at(0, 3, TW, A(LGRAY, BLACK), "RAM %.1f MB:", m_total);
    x = 13;
    for (s = 0; s < 5; s++) {                  /* legend, same colours as the bar */
        static const char *const nm[5] = { "model", "weights", "cache", "other", "free" };
        char t[32];
        if (s == 1)
            snprintf(t, sizeof t, "%s %.1f/%.1f", nm[s], seg[s], w_size);
        else
            snprintf(t, sizeof t, "%s %.1f", nm[s], seg[s]);
        put(x, 3, s == 4 ? 0xFA : 0xFE, A(s == 4 ? LGRAY : col[s], BLACK));
        puts_at(x + 2, 3, t, A(LGRAY, BLACK));
        x += strlen(t) + 3;
    }
}

/* ------------------------------------------------------------ status */
static double cpu_now(void)
{
    struct timespec t;
    if (!have_clk || done || clock_gettime(cpu_clk, &t) < 0)
        return -1;
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void draw_status(void)
{
    double c = cpu_now();
    int np = H->n_prompt;

    printf_at(1, 0, 40, A(WHITE, BLACK), "%s", H->name);
    if (paused)
        printf_at(34, 0, 30, A(WHITE, RED), " PAUSED ");
    else if (done)
        printf_at(34, 0, 30, H->finished ? A(LGREEN, BLACK) : A(LRED, BLACK),
                  H->finished ? "finished - Ctrl+C to quit" : "model stopped - Ctrl+C to quit");
    else
        printf_at(34, 0, 30, A(LGRAY, BLACK), "%s", "");
    puts_at(TW - 9, 0, "486DX-33", A(DGRAY, BLACK));

    if (done)
        printf_at(1, 2, 44, A(LGRAY, BLACK), "%d tokens generated", H->n_gen);
    else if (H->chat) {
        char out[24] = "";
        if (!H->in_prompt && H->stage == nst - 2)
            snprintf(out, sizeof out, "  OUT %d%%", H->prog / 10);
        if (H->waiting)
            printf_at(1, 2, 44, A(LGREEN, BLACK), "your turn  (context %d/%d)", H->pos + 1, H->n_ctx);
        else
            printf_at(1, 2, 44, A(LGRAY, BLACK), "%s %d/%d  this token %5.1f s%s",
                      H->in_prompt ? "reading" : "writing", H->pos + 1, H->n_ctx,
                      c >= 0 && H->stage >= 0 ? c - H->tok_cpu0 : 0.0, out);
    } else if (H->in_prompt)
        printf_at(1, 2, 44, A(LGRAY, BLACK), "prompt token %d/%d  this token %5.1f s",
                  H->pos + 1, np - 1, c >= 0 && H->stage >= 0 ? c - H->tok_cpu0 : 0.0);
    else {
        char out[24] = "";
        if (H->stage == nst - 2)
            snprintf(out, sizeof out, "  OUT %d%%", H->prog / 10);
        printf_at(1, 2, 44, A(LGRAY, BLACK), "token %d/%d  this token %5.1f s%s",
                  H->n_gen + 1, H->n_steps, c >= 0 && H->stage >= 0 ? c - H->tok_cpu0 : 0.0, out);
    }
    printf_at(46, 2, TW - 46, A(LCYAN, BLACK), "avg %.2f s/token, %s %.2f",
              H->n_gen ? H->cpu_gen / H->n_gen : 0.0, H->chat ? "reading" : "prompt",
              H->n_prompt_done ? H->cpu_prompt / H->n_prompt_done : 0.0);
}

static void draw(void)
{
    int k;
    if (H->text_len != conv) {
        convert();
        wrap();
    }
    draw_status();
    draw_stages();
    draw_ram();
    for (k = 0; k < TW; k++)
        put(k, 4, k == BAR_X - 1 ? 0xC2 : k == BAR_X + BAR_W ? 0xC2 : 0xC4, A(DGRAY, BLACK));
    draw_text();
    frame_no++;
}

/* ------------------------------------------------------------ keys */
/* the 486's own keyboard (input event device, grabbed so the console underneath
   doesn't see it) and the terminal llmviz runs in */
enum { K_NONE = 0, K_QUIT = -1, K_ENTER = -2, K_BS = -3 };   /* or a character */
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
        if (ioctl(fd, EVIOCGBIT(EV_KEY, sizeof bits), bits) >= 0 && HAS(KEY_A) && HAS(KEY_SPACE) &&
            ioctl(fd, EVIOCGRAB, 1) == 0)
            kbd_fd = fd;
        else
            close(fd);
    }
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
    if (kbd_fd >= 0) { close(kbd_fd); kbd_fd = -1; }
    if (tio_raw) { tcsetattr(0, TCSANOW, &tio_saved); tio_raw = 0; }
}

#ifndef SIMVGA
/* US layout, evdev key code -> character (0: none), plain and with Shift */
static const char km_lo[] = "\0\0" "1234567890-=" "\0\0" "qwertyuiop[]" "\0\0" "asdfghjkl;'`"
                            "\0\\" "zxcvbnm,./" "\0*\0 ";
static const char km_hi[] = "\0\0" "!@#$%^&*()_+" "\0\0" "QWERTYUIOP{}" "\0\0" "ASDFGHJKL:\"~"
                            "\0|" "ZXCVBNM<>?" "\0*\0 ";
static int shift_down, caps;
#endif
static int kq[64], kq_n, esc;                  /* keys waiting to be handled */

static void kq_push(int k)
{
    if (kq_n < (int)(sizeof kq / sizeof kq[0]))
        kq[kq_n++] = k;
}

/* wait up to ms for keys from either keyboard and queue them */
static void poll_keys(int ms)
{
    struct pollfd p[2];
    unsigned char b[64];
    int n = 0, i, j, k;

    if (kbd_fd >= 0) { p[n].fd = kbd_fd; p[n].events = POLLIN; n++; }
    if (tio_raw)     { p[n].fd = 0;      p[n].events = POLLIN; n++; }
    if (n == 0) { usleep(ms * 1000); return; }
    if (poll(p, n, ms) <= 0)
        return;
    for (i = 0; i < n; i++) {
        if (!(p[i].revents & POLLIN))
            continue;
#ifndef SIMVGA
        if (p[i].fd == kbd_fd) {
            struct input_event ev[16];
            int m = read(kbd_fd, ev, sizeof ev) / (int)sizeof ev[0];
            for (k = 0; k < m; k++) {
                int c = ev[k].code;
                if (ev[k].type != EV_KEY)
                    continue;
                if (c == KEY_LEFTCTRL || c == KEY_RIGHTCTRL)
                    ctrl_down = ev[k].value != 0;
                else if (c == KEY_LEFTSHIFT || c == KEY_RIGHTSHIFT)
                    shift_down = ev[k].value != 0;
                else if (ev[k].value == 0)
                    ;                                  /* key released */
                else if (c == KEY_C && ctrl_down)
                    kq_push(K_QUIT);
                else if (c == KEY_CAPSLOCK && ev[k].value == 1)
                    caps = !caps;
                else if (c == KEY_ENTER || c == KEY_KPENTER)
                    kq_push(K_ENTER);
                else if (c == KEY_BACKSPACE)
                    kq_push(K_BS);                     /* repeats while held */
                else if (c < (int)sizeof km_lo && km_lo[c]) {
                    int up = shift_down ^ (caps && km_lo[c] >= 'a' && km_lo[c] <= 'z');
                    kq_push((unsigned char)(up ? km_hi[c] : km_lo[c]));
                }
            }
            continue;
        }
#endif
        k = read(0, b, sizeof b);                       /* the terminal: plain bytes */
        for (j = 0; j < k; j++) {
            if (esc == 1) { esc = b[j] == '[' || b[j] == 'O' ? 2 : 0; continue; }
            if (esc == 2) { if (b[j] >= 0x40 && b[j] <= 0x7E) esc = 0; continue; }
            if (b[j] == 0x1B) esc = 1;                  /* arrow keys etc.: skipped */
            else if (b[j] == '\r' || b[j] == '\n') kq_push(K_ENTER);
            else if (b[j] == 0x7F || b[j] == 0x08) kq_push(K_BS);
            else if (b[j] >= 32 && b[j] < 127) kq_push(b[j]);
        }
    }
}

/* one key: Ctrl+C quits; while the model waits, keys edit the line and Enter sends
   it; otherwise Space pauses and resumes the model */
static void handle_key(int k)
{
    if (k == K_QUIT) {
        quit_req = 1;
    } else if (H->waiting && !done && !paused) {
        if (k == K_ENTER) {
            inbuf[inlen++] = '\n';
            if (to_model >= 0 && write(to_model, inbuf, inlen) < 0)
                perror("llmviz: to the model");
            H->waiting = 0;                     /* until the model asks again */
            inlen = 0;
        } else if (k == K_BS) {
            if (inlen) inlen--;
        } else if (k > 0 && inlen < (int)sizeof inbuf - 2) {
            inbuf[inlen++] = k;
        }
    } else if (k == ' ' && !done) {             /* stop / continue the model */
        paused = !paused;
        kill(child, paused ? SIGSTOP : SIGCONT);
    }
}

/* ------------------------------------------------------------ main */
static int attach(void)
{
    struct stat sb;
    int fd = open(shm_path, O_RDWR);
    LzHdr *h;
    if (fd < 0)
        return 0;
    if (fstat(fd, &sb) < 0 || sb.st_size < (off_t)sizeof(LzHdr)) { close(fd); return 0; }
    h = mmap(NULL, sizeof(LzHdr), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (h == MAP_FAILED) return 0;
    if (h->magic != LZ_MAGIC || !h->ready) { munmap(h, sizeof(LzHdr)); return 0; }
    H = h;
    return 1;
}

static void on_signal(int s) { (void)s; quit_req = 1; }

static void usage(void)
{
    fprintf(stderr, "usage: llmviz [-r HZ] program [args...]\n");
    exit(2);
}

int main(int argc, char **argv)
{
    double hz = 5.0, t, t0;
    int a = 1, st = 0, child_status = -1;

    for (; a < argc && argv[a][0] == '-'; a++) {
        if (a + 1 >= argc) usage();
        if (!strcmp(argv[a], "-r")) hz = atof(argv[++a]);
        else usage();
    }
    if (a >= argc || hz <= 0) usage();

    snprintf(shm_path, sizeof shm_path, "/tmp/llmviz.%d", (int)getpid());
    unlink(shm_path);
    setenv("LLMVIZ_SHM", shm_path, 1);
    {
        int pfd[2];                             /* the model's stdin: what is typed here */
        if (pipe(pfd) < 0) { perror("llmviz: pipe"); return 1; }
        child = fork();
        if (child == 0) {
            dup2(pfd[0], 0);
            close(pfd[0]);
            close(pfd[1]);
        } else {
            close(pfd[0]);
            to_model = pfd[1];
        }
    }
    if (child < 0) { perror("llmviz: fork"); return 1; }
    if (child == 0) {
        execvp(argv[a], argv + a);
        perror("llmviz: exec");
        _exit(127);
    }
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGHUP, on_signal);
    signal(SIGPIPE, SIG_IGN);

    while (!attach()) {                        /* the model publishes once it is loaded */
        if (waitpid(child, &st, WNOHANG) == child || quit_req) {
            fprintf(stderr, "llmviz: %s exited without attaching (no llmviz hooks?)\n", argv[a]);
            unlink(shm_path);
            return 1;
        }
        usleep(20000);
    }
    if (H->version != LZ_VERSION) {
        fprintf(stderr, "llmviz: %s uses another llmshm.h version, rebuild it\n", argv[a]);
        kill(child, SIGTERM);
        unlink(shm_path);
        return 1;
    }
    have_clk = clock_getcpuclockid(child, &cpu_clk) == 0;
    stages_init();
    weights_open();
    H->attached = 1;

    keys_open();
    vt = vga_text_open();
    if (!vt) {
        fprintf(stderr, "llmviz: no text screen, just waiting for the model\n");
        vt = malloc(sizeof sh);
    }
    memset(on, 0xFF, sizeof on);               /* force the first full draw */

    while (!quit_req) {
        t0 = now();
        if (!done && waitpid(child, &st, WNOHANG) == child) {
            done = 1;
            child_status = st;
        }
        sample_ram();
        draw();
        flush();
        while (!quit_req && (t = 1.0 / hz - (now() - t0)) > 0) {
            int i, n;
            poll_keys((int)(t * 1000) + 1);
            n = kq_n;
            kq_n = 0;
            for (i = 0; i < n; i++)
                handle_key(kq[i]);
            if (n) {                            /* show typing and pauses at once */
                draw_status();
                draw_text();
                flush();
            }
        }
    }

    if (!done) {
        kill(child, SIGTERM);
        if (paused)
            kill(child, SIGCONT);              /* a stopped process can't act on SIGTERM */
        waitpid(child, &st, 0);
    }
    keys_close();
#ifdef SIMVGA
    if (getenv("SIMTEXT"))
        vga_text_dump(getenv("SIMTEXT"));
#endif
    vga_close();
    unlink(shm_path);

    printf("\nllmviz: %s, %s\n", H->name, done ? (H->finished ? "finished" : "model stopped")
                                               : "stopped with Ctrl+C");
    printf("  tokens generated:    %d (and %d prompt tokens)\n", H->n_gen, H->n_prompt_done);
    printf("  CPU time per token:  %.1f s generated, %.1f s prompt\n",
           H->n_gen ? H->cpu_gen / H->n_gen : 0.0,
           H->n_prompt_done ? H->cpu_prompt / H->n_prompt_done : 0.0);
    printf("  peak RAM:            %.1f MB model process (largest resident set, incl. mapped weights)\n",
           peak_hwm);
    printf("  weights in RAM:      up to %.1f of %.1f MB\n", peak_w, w_size);
    return child_status >= 0 && WIFEXITED(child_status) ? WEXITSTATUS(child_status) : 130;
}
