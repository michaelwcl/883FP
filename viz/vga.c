/*
 * vga.c - see vga.h.
 *
 * Text mode is restored completely on exit: the CRTC/sequencer/graphics/
 * attribute registers, the DAC palette and the console font (plane 2) are
 * saved first. The kernel console redraws the text itself when we hand the
 * VT back with KD_TEXT.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include "vga.h"
#ifndef SIMVGA
#include <sys/io.h>
#include <linux/kd.h>
#endif

unsigned char fb[VW * VH];
static unsigned char *vmem;
static int dirty0 = VH, dirty1 = -1;
static unsigned char font[256][8];      /* 8x8, squashed from the 8x16 console font */
static int is_open;

/* The video BIOS keeps an 8x8 font (2 KB, 256 chars) for its graphics modes.
   Find it by shape, whatever the design: chars 0x00 and 0x20 blank, 0xDB a
   full block, 0xDC the lower half block, 0xDF the upper half block. */
static long find_font8(const unsigned char *rom, long n)
{
    static const unsigned char want[5][8] = {
        {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
        {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF},
        {0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF}, {0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0} };
    static const int ch[5] = { 0x00, 0x20, 0xDB, 0xDC, 0xDF };
    long o;
    int k;
    for (o = 0; o + 2048 <= n; o++) {
        for (k = 0; k < 5 && !memcmp(rom + o + ch[k] * 8, want[k], 8); k++)
            ;
        if (k == 5 && rom[o + 0x41 * 8 + 3])        /* and 'A' is not blank */
            return o;
    }
    return -1;
}

static int use_font8(const unsigned char *rom, long n, long base)
{
    long o = find_font8(rom, n);
    if (o < 0) {
        fprintf(stderr, "viz: no 8x8 font in the video BIOS, using the squashed console font\n");
        return 0;
    }
    memcpy(font, rom + o, sizeof(font));
    fprintf(stderr, "viz: using the video BIOS 8x8 font at %05lX\n", base + o);
    return 1;
}

static void make_font(const unsigned char *f16)   /* 32 bytes per char, 16 rows used */
{
    int c, r;
    for (c = 0; c < 256; c++)
        for (r = 0; r < 8; r++)
            font[c][r] = f16[c * 32 + 2 * r] | f16[c * 32 + 2 * r + 1];
}

#ifdef SIMVGA
/* ------------------------------------------------------------ simulation */
static unsigned char simv[VW * VH];
static unsigned char pal[256][3];
static void dac(int i, int r, int g, int b) { pal[i][0] = r; pal[i][1] = g; pal[i][2] = b; }

static void load_sim_font(void)
{
    static unsigned char f16[256 * 32];
    FILE *f = fopen(getenv("SIMFONT") ? getenv("SIMFONT") : "font8x16.bin", "rb");
    if (f) {
        if (fread(f16, 1, sizeof(f16), f) != sizeof(f16))
            memset(f16, 0, sizeof(f16));
        fclose(f);
    }
    make_font(f16);
    if (getenv("SIMROM") && (f = fopen(getenv("SIMROM"), "rb")) != NULL) {
        static unsigned char rom[65536];
        long n = fread(rom, 1, sizeof(rom), f);
        fclose(f);
        use_font8(rom, n, 0xC0000);
    }
}

static unsigned short simtext[TW * TH];

void vga_text_dump(const char *name)
{
    FILE *f = fopen(name, "w");
    int x, y;
    if (!f) return;
    for (y = 0; y < TH; y++) {
        for (x = 0; x < TW; x++) {
            int c = simtext[y * TW + x] & 0xFF;
            fputc(c >= 32 && c < 127 ? c : c == 0 ? ' ' : '#', f);
        }
        fputc('\n', f);
    }
    fclose(f);
}

void vga_snapshot(const char *name)
{
    FILE *f = fopen(name, "wb");
    int i;
    if (!f) return;
    fprintf(f, "P6 %d %d 63\n", VW, VH);
    for (i = 0; i < VW * VH; i++)
        fwrite(pal[simv[i]], 1, 3, f);
    fclose(f);
}
#else
/* ------------------------------------------------------------- hardware */
static int ttyfd = -1;
static unsigned char s_misc, s_seq[5], s_crtc[25], s_gc[9], s_attr[21], s_dac[768];
static unsigned char *s_font;

static void dac(int i, int r, int g, int b)
{
    outb(i, 0x3C8); outb(r, 0x3C9); outb(g, 0x3C9); outb(b, 0x3C9);
}
static void wr(int port, int idx, int val) { outb(idx, port); outb(val, port + 1); }
static int rdr(int port, int idx) { outb(idx, port); return inb(port + 1); }

static void save_regs(void)
{
    int i;
    s_misc = inb(0x3CC);
    for (i = 0; i < 5; i++)  s_seq[i] = rdr(0x3C4, i);
    for (i = 0; i < 25; i++) s_crtc[i] = rdr(0x3D4, i);
    for (i = 0; i < 9; i++)  s_gc[i] = rdr(0x3CE, i);
    for (i = 0; i < 21; i++) {
        inb(0x3DA); outb(i, 0x3C0); s_attr[i] = inb(0x3C1);
    }
    inb(0x3DA); outb(0x20, 0x3C0);
    outb(0, 0x3C7);
    for (i = 0; i < 768; i++)
        s_dac[i] = inb(0x3C9);
}

static void load_regs(unsigned char misc, const unsigned char *seq, const unsigned char *crtc,
                      const unsigned char *gc, const unsigned char *attr)
{
    int i;
    outb(misc, 0x3C2);
    wr(0x3C4, 0, 0x01);                             /* sync reset while changing */
    for (i = 1; i < 5; i++)
        wr(0x3C4, i, seq[i]);
    wr(0x3C4, 0, seq[0]);
    wr(0x3D4, 0x11, rdr(0x3D4, 0x11) & 0x7F);       /* unlock CRTC 0-7 */
    for (i = 0; i < 25; i++)
        wr(0x3D4, i, i == 0x11 ? (crtc[i] & 0x7F) : crtc[i]);
    wr(0x3D4, 0x11, crtc[0x11]);
    for (i = 0; i < 9; i++)
        wr(0x3CE, i, gc[i]);
    for (i = 0; i < 21; i++) {
        inb(0x3DA); outb(i, 0x3C0); outb(attr[i], 0x3C0);
    }
    inb(0x3DA); outb(0x20, 0x3C0);
}

/* plane 2 holds the font in text mode; read it / write it back */
static void font_io(int write)
{
    wr(0x3C4, 4, 0x06);           /* sequential, no odd/even */
    wr(0x3CE, 5, 0x00);           /* write mode 0, read mode 0, no odd/even */
    wr(0x3CE, 6, 0x05);           /* graphics, A0000-AFFFF */
    if (write) {
        wr(0x3CE, 1, 0x00); wr(0x3CE, 3, 0x00); wr(0x3CE, 8, 0xFF);
        wr(0x3C4, 2, 0x04);       /* write plane 2 only */
        memcpy(vmem, s_font, 8192);
    } else {
        wr(0x3CE, 4, 0x02);       /* read plane 2 */
        memcpy(s_font, vmem, 8192);
    }
}

/* 80x50 text: load the 8x8 font into plane 2 (32-byte slots, rows 8-31 unused), then go
   back to the saved text-mode registers with 8-line character cells and blink off */
static void set_text50(void)
{
    static unsigned char f8[8192];
    int c;
    memset(f8, 0, sizeof f8);
    for (c = 0; c < 256; c++)
        memcpy(f8 + c * 32, font[c], 8);
    wr(0x3C4, 4, 0x06);                            /* plane access, as in font_io() */
    wr(0x3CE, 5, 0x00);
    wr(0x3CE, 6, 0x05);
    wr(0x3CE, 1, 0x00); wr(0x3CE, 3, 0x00); wr(0x3CE, 8, 0xFF);
    wr(0x3C4, 2, 0x04);                            /* write plane 2 only */
    memcpy(vmem, f8, sizeof f8);
    load_regs(s_misc, s_seq, s_crtc, s_gc, s_attr);
    wr(0x3D4, 0x09, (s_crtc[0x09] & 0xE0) | 7);    /* 8 scan lines per row: 400/8 = 50 rows */
    wr(0x3D4, 0x0A, 0x20);                         /* cursor off */
    wr(0x3D4, 0x0C, 0); wr(0x3D4, 0x0D, 0);        /* display starts at B8000 */
    inb(0x3DA); outb(0x10, 0x3C0); outb(s_attr[0x10] & ~0x08, 0x3C0);   /* blink off */
    inb(0x3DA); outb(0x20, 0x3C0);
}

/* mode X: mode 13h with chain-4 off and 480-line timing (each line doubled) */
static void set_modex(void)
{
    static const unsigned char seq[5] = { 0x03, 0x01, 0x0F, 0x00, 0x06 };
    static const unsigned char crtc[25] = {
        0x5F, 0x4F, 0x50, 0x82, 0x54, 0x80, 0x0D, 0x3E, 0x00, 0x41, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0xEA, 0xAC, 0xDF, 0x28, 0x00, 0xE7, 0x06, 0xE3, 0xFF };
    static const unsigned char gc[9] = { 0, 0, 0, 0, 0, 0x40, 0x05, 0x0F, 0xFF };
    static const unsigned char attr[21] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0x41, 0, 0x0F, 0, 0 };
    load_regs(0xE3, seq, crtc, gc, attr);
    wr(0x3C4, 2, 0x0F);                            /* clear all four planes */
    memset(vmem, 0, 65536);
}

void vga_snapshot(const char *name) { (void)name; }
#endif

static void set_palette(void)
{
    static const unsigned char ui[12][3] = {
        {0, 0, 0}, {5, 5, 9}, {22, 22, 26}, {58, 58, 60}, {14, 50, 14}, {63, 54, 0},
        {58, 12, 12}, {16, 28, 60}, {10, 46, 52}, {13, 13, 17}, {8, 24, 8}, {63, 34, 0} };
    int i;
    for (i = 0; i < 12; i++)
        dac(i, ui[i][0], ui[i][1], ui[i][2]);
    /* heat map (inferno-like): black, purple, red, orange, pale yellow */
    static const unsigned char key[5][3] = {
        {0, 0, 1}, {22, 4, 27}, {47, 14, 21}, {62, 35, 2}, {63, 63, 41} };
    for (i = 0; i < N_HEAT; i++) {
        int s = i * 4 * 256 / (N_HEAT - 1), k = s >> 8, f = s & 255;
        if (k > 3) { k = 3; f = 256; }
        dac(C_HEAT0 + i, key[k][0] + (key[k + 1][0] - key[k][0]) * f / 256,
            key[k][1] + (key[k + 1][1] - key[k][1]) * f / 256,
            key[k][2] + (key[k + 1][2] - key[k][2]) * f / 256);
    }
    for (i = 0; i < N_GRAY; i++)
        dac(C_GRAY0 + i, i * 63 / (N_GRAY - 1), i * 63 / (N_GRAY - 1), i * 63 / (N_GRAY - 1));
    vga_cube();
}

void vga_cube(void)
{
    int r, g, b;
    for (r = 0; r < 6; r++)
        for (g = 0; g < 6; g++)
            for (b = 0; b < 5; b++)
                dac(C_CUBE0 + (r * 6 + g) * 5 + b, r * 63 / 5, g * 63 / 5, b * 63 / 4);
}

void vga_colors(int first, int n, unsigned char (*rgb)[3])
{
    int i;
    for (i = 0; i < n; i++)
        dac(first + i, rgb[i][0] >> 2, rgb[i][1] >> 2, rgb[i][2] >> 2);
}

int vga_open(void)
{
#ifdef SIMVGA
    vmem = simv;
    load_sim_font();
#else
    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) { perror("viz: /dev/mem"); return 0; }
    vmem = mmap(NULL, 65536, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0xA0000);
    close(fd);
    if (vmem == MAP_FAILED) { perror("viz: mmap 0xA0000"); return 0; }
    if (ioperm(0x3B0, 0x30, 1) < 0) { perror("viz: ioperm"); return 0; }
    s_font = malloc(8192);

    /* stop the console drawing; vgacon blanks the text itself here */
    ttyfd = open("/dev/tty1", O_RDWR);
    if (ttyfd < 0 || ioctl(ttyfd, KDSETMODE, KD_GRAPHICS) < 0)
        perror("viz: KDSETMODE (console may draw over the picture)");
    save_regs();
    font_io(0);
    make_font(s_font);
    {
        int fd2 = open("/dev/mem", O_RDONLY);
        unsigned char *rom = fd2 < 0 ? MAP_FAILED :
            mmap(NULL, 65536, PROT_READ, MAP_SHARED, fd2, 0xC0000);
        if (fd2 >= 0) close(fd2);
        if (rom != MAP_FAILED) {
            use_font8(rom, 65536, 0xC0000);
            munmap(rom, 65536);
        }
    }
    set_modex();
#endif
    set_palette();
    memset(fb, 0, sizeof(fb));
    dirty0 = 0; dirty1 = VH - 1;
    is_open = 1;
    vga_flush();
    return 1;
}

unsigned short *vga_text_open(void)
{
#ifdef SIMVGA
    load_sim_font();
    is_open = 1;
    return simtext;
#else
    int fd = open("/dev/mem", O_RDWR | O_SYNC), fd2;
    unsigned char *rom;
    if (fd < 0) { perror("llmviz: /dev/mem"); return NULL; }
    vmem = mmap(NULL, 0x20000, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0xA0000);
    close(fd);
    if (vmem == MAP_FAILED) { perror("llmviz: mmap 0xA0000"); return NULL; }
    if (ioperm(0x3B0, 0x30, 1) < 0) { perror("llmviz: ioperm"); return NULL; }
    s_font = malloc(8192);
    fd2 = open("/dev/mem", O_RDONLY);
    rom = fd2 < 0 ? MAP_FAILED : mmap(NULL, 65536, PROT_READ, MAP_SHARED, fd2, 0xC0000);
    if (fd2 >= 0) close(fd2);
    if (rom == MAP_FAILED || !use_font8(rom, 65536, 0xC0000)) {
        fprintf(stderr, "llmviz: needs the video BIOS 8x8 font\n");
        return NULL;
    }
    munmap(rom, 65536);

    /* stop the console drawing (vgacon clears the screen and hides the cursor) */
    ttyfd = open("/dev/tty1", O_RDWR);
    if (ttyfd < 0 || ioctl(ttyfd, KDSETMODE, KD_GRAPHICS) < 0)
        perror("llmviz: KDSETMODE (console may draw over the view)");
    save_regs();
    font_io(0);                                    /* save the console font */
    set_text50();
    is_open = 1;
    {
        unsigned short *t = (unsigned short *)(vmem + 0x18000);
        int i;
        for (i = 0; i < TW * TH; i++)
            t[i] = 0x0720;
        return t;
    }
#endif
}

void vga_close(void)
{
    if (!is_open)
        return;
    is_open = 0;
#ifndef SIMVGA
    {
        int i;
        font_io(1);
        load_regs(s_misc, s_seq, s_crtc, s_gc, s_attr);
        outb(0, 0x3C8);
        for (i = 0; i < 768; i++)
            outb(s_dac[i], 0x3C9);
        if (ttyfd >= 0) {
            ioctl(ttyfd, KDSETMODE, KD_TEXT);   /* console redraws its text */
            close(ttyfd);
        }
    }
#endif
}

void vga_flush(void)
{
    if (dirty1 < dirty0)
        return;
#ifdef SIMVGA
    memcpy(vmem + dirty0 * VW, fb + dirty0 * VW, (dirty1 - dirty0 + 1) * VW);
#else
    {   /* unchained: pixel x of a row lives in plane x%4 at byte x/4 */
        int p, y, x;
        for (p = 0; p < 4; p++) {
            wr(0x3C4, 2, 1 << p);
            for (y = dirty0; y <= dirty1; y++) {
                unsigned char *d = vmem + y * (VW / 4);
                const unsigned char *s = fb + y * VW + p;
                for (x = 0; x < VW / 4; x++)
                    d[x] = s[4 * x];
            }
        }
    }
#endif
    dirty0 = VH;
    dirty1 = -1;
}

/* ------------------------------------------------------------ drawing kit */
static void dirty(int y0, int y1)
{
    if (y0 < dirty0) dirty0 = y0;
    if (y1 > dirty1) dirty1 = y1;
}

void px(int x, int y, int c)
{
    if ((unsigned)x < VW && (unsigned)y < VH) {
        fb[y * VW + x] = c;
        dirty(y, y);
    }
}

void fill(int x, int y, int w, int h, int c)
{
    int j;
    if (x < 0) { w += x; x = 0; }
    if (y < 0) { h += y; y = 0; }
    if (x + w > VW) w = VW - x;
    if (y + h > VH) h = VH - y;
    if (w <= 0 || h <= 0)
        return;
    for (j = 0; j < h; j++)
        memset(fb + (y + j) * VW + x, c, w);
    dirty(y, y + h - 1);
}

void frame(int x, int y, int w, int h, int c)
{
    fill(x, y, w, 1, c);
    fill(x, y + h - 1, w, 1, c);
    fill(x, y, 1, h, c);
    fill(x + w - 1, y, 1, h, c);
}

void text(int x, int y, const char *s, int c)
{
    int r, b;
    for (; *s; s++, x += 8)
        for (r = 0; r < 8; r++)
            for (b = 0; b < 8; b++)
                if (font[(unsigned char)*s][r] & (0x80 >> b))
                    px(x + b, y + r, c);
}

void textf(int x, int y, int w, int c, const char *fmt, ...)
{
    char s[80];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(s, sizeof(s), fmt, ap);
    va_end(ap);
    if (w > 0) {
        fill(x, y, w, 8, C_BG);
        if ((int)strlen(s) > w / 8)
            s[w / 8] = 0;
    }
    text(x, y, s, c);
}

void bar(int x, int y, int w, int h, double frac, int c)
{
    int fw = (int)(frac * (w - 2) + 0.5);
    if (fw < 0) fw = 0;
    if (fw > w - 2) fw = w - 2;
    frame(x, y, w, h, C_DIM);
    fill(x + 1, y + 1, fw, h - 2, c);
    fill(x + 1 + fw, y + 1, w - 2 - fw, h - 2, C_PANEL);
}

int heat(float v, float lo, float hi)
{
    int g = hi > lo ? (int)((v - lo) / (hi - lo) * (N_HEAT - 1) + 0.5f) : 0;
    return C_HEAT0 + (g < 0 ? 0 : g > N_HEAT - 1 ? N_HEAT - 1 : g);
}

int rgb_dither(int r, int g, int b, int x, int y)
{
    static const int bayer[3][3] = { {0, 7, 3}, {6, 4, 2}, {5, 1, 8} };
    int t = bayer[y % 3][x % 3] * 255 / 9 + 14;
    int R = (r * 5 + t) / 255, G = (g * 5 + t) / 255, B = (b * 4 + t) / 255;
    if (R > 5) R = 5;
    if (G > 5) G = 5;
    if (B > 4) B = 4;
    return C_CUBE0 + (R * 6 + G) * 5 + B;
}
