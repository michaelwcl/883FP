/*
 * vga.h - VGA "mode X" (320x240, 256 colours, square pixels) from Linux
 * userspace on the 486. Draws into a back buffer; vga_flush() copies the
 * changed rows to the card (unchained: one pass per memory plane).
 * Needs root, CONFIG_DEVMEM, CONFIG_X86_IOPL_IOPERM and a VGA text console.
 * Build with -DSIMVGA to draw into memory and write PPM snapshots instead.
 */
#ifndef VGA_H
#define VGA_H

#define VW 320
#define VH 240

/* palette: 0-15 UI colours, 16-47 heat map, 48-227 6x6x5 colour cube, 228-255 grays */
enum { C_BG, C_PANEL, C_DIM, C_TEXT, C_GREEN, C_YELLOW, C_RED, C_BLUE,
       C_CYAN, C_FRAME, C_DGREEN, C_ORANGE };
#define C_HEAT0 16
#define N_HEAT 32
#define C_CUBE0 48
#define C_GRAY0 228
#define N_GRAY 28

extern unsigned char fb[VW * VH];

int  vga_open(void);            /* 1 = graphics on */
void vga_close(void);           /* restores text mode, font and console */
void vga_flush(void);
void vga_snapshot(const char *name);  /* SIMVGA only: write a PPM */

void px(int x, int y, int c);
void fill(int x, int y, int w, int h, int c);
void frame(int x, int y, int w, int h, int c);
void text(int x, int y, const char *s, int c);
void textf(int x, int y, int w, int c, const char *fmt, ...)
    __attribute__((format(printf, 5, 6)));
void bar(int x, int y, int w, int h, double frac, int c);
int  heat(float v, float lo, float hi);   /* activation -> heat-map colour */
int  rgb_dither(int r, int g, int b, int x, int y);  /* 0-255 inputs, fixed colour cube */
void vga_colors(int first, int n, unsigned char (*rgb)[3]);  /* 0-255 inputs */
void vga_cube(void);            /* (re)load the fixed colour cube into 48-227 */
#define N_CUBE 180              /* entries 48-227: cube, or one photo's own palette */

/* Text mode 80x50 instead (llmviz): the BIOS 8x8 font in VGA text mode, blink off so
   all 16 background colours work. Cells are char | attr << 8 (attr = fg | bg << 4).
   vga_close() restores the console as for graphics. */
#define TW 80
#define TH 50
unsigned short *vga_text_open(void);  /* NULL on failure */
void vga_text_dump(const char *name);  /* SIMVGA only: write the screen as plain text */

#endif
