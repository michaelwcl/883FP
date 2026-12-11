/*
 * llmshm.h - lets an LLM program (tsrun) publish its live state to llmviz.
 *
 * llmviz starts the model with LLMVIZ_SHM=<file> in the environment. The model
 * then writes a small status block into that file (mmap, llmviz reads it) and
 * appends the text it prints. Without LLMVIZ_SHM every hook is one not-taken
 * branch, so benchmark runs are unchanged.
 *
 * Stages of one token: 0 embedding, 1+2l attention of layer l, 2+2l MLP of
 * layer l, then 2L+1 final norm, 2L+2 output layer, 2L+3 picking the token.
 * Prompt tokens stop after the last layer.
 *
 * Conversation mode (chatrun -i): the model sets chat, and waiting while it
 * reads the next message from stdin; llmviz then collects the typed line and
 * writes it to the model's stdin. hl0..hl1 is the byte range of the printed
 * text whose token is going through the model (none: hl1 <= hl0).
 *
 * Header-only: include it in exactly one .c file.
 */
#ifndef LLMSHM_H
#define LLMSHM_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>

#define LZ_MAGIC   0x4D4C4C56U      /* "VLLM" */
#define LZ_VERSION 2
#define LZ_TEXT    16384            /* bytes of printed text kept */

typedef struct {
    uint32_t magic, version;
    char name[32];
    char model_file[128];           /* weights file: llmviz checks how much of it is in RAM */
    int32_t n_layer, n_prompt, n_steps;
    /* written by llmviz */
    volatile int32_t attached;
    /* written by the model */
    volatile int32_t ready, finished;
    volatile int32_t pos, stage, in_prompt, prog;   /* prog: output layer done, per mille */
    volatile int32_t n_prompt_done, n_gen;          /* finished tokens */
    volatile double tok_cpu0;                       /* model CPU clock at the current token's start */
    volatile double cpu_prompt, cpu_gen;            /* CPU seconds of the finished tokens */
    volatile int32_t chat, waiting, n_ctx;          /* conversation mode */
    volatile int32_t hl0, hl1;                      /* highlighted text bytes */
    volatile int32_t text_len;
    unsigned char text[LZ_TEXT];
    unsigned char kind[LZ_TEXT];    /* per byte: bit 0 token parity, bit 1 generated */
} LzHdr;

#ifndef LZ_TYPES_ONLY          /* llmviz.c only needs the layout */
static LzHdr *lz;
static int lz_parity;

#define LZ_STAGE(s)  do { if (lz) lz->stage = (s); } while (0)
#define LZ_PROG(pm)  do { if (lz) lz->prog = (pm); } while (0)

static double lz_cpu(void)
{
    struct timespec t;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* Call once the model is loaded. Waits up to 3 s for llmviz to attach. */
static void lz_init(const char *name, const char *model_file, int n_layer, int n_prompt, int n_steps)
{
    const char *path = getenv("LLMVIZ_SHM");
    int fd, i;
    void *p;

    if (!path)
        return;
    fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0 || ftruncate(fd, sizeof(LzHdr)) < 0) {
        perror("llmshm");
        if (fd >= 0) close(fd);
        return;
    }
    p = mmap(NULL, sizeof(LzHdr), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { perror("llmshm: mmap"); return; }
    lz = p;                                     /* file starts zeroed */
    lz->version = LZ_VERSION;
    snprintf(lz->name, sizeof lz->name, "%s", name);
    if (model_file[0] == '/' || !getcwd(lz->model_file, sizeof(lz->model_file) - 40))
        strncpy(lz->model_file, model_file, sizeof(lz->model_file) - 1);
    else {                                      /* absolute path, for llmviz */
        strcat(lz->model_file, "/");
        strncat(lz->model_file, model_file, 32);
    }
    lz->n_layer = n_layer;
    lz->n_prompt = n_prompt;
    lz->n_steps = n_steps;
    lz->stage = -1;
    lz->magic = LZ_MAGIC;
    lz->ready = 1;
    for (i = 0; i < 300 && !lz->attached; i++)
        usleep(10000);
}

/* printed text: one call per token */
static void lz_text(const char *s, int n, int generated)
{
    int i;
    if (!lz) return;
    for (i = 0; i < n && lz->text_len < LZ_TEXT; i++) {
        lz->text[lz->text_len] = s[i];
        lz->kind[lz->text_len] = lz_parity | (generated ? 2 : 0);
        lz->text_len++;
    }
    lz_parity ^= 1;
}

static void lz_tok_begin(int pos, int in_prompt)
{
    if (!lz) return;
    lz->pos = pos;
    lz->in_prompt = in_prompt;
    lz->prog = 0;
    lz->tok_cpu0 = lz_cpu();
}

static void lz_tok_end(int in_prompt, double cpu)
{
    if (!lz) return;
    if (in_prompt) { lz->cpu_prompt += cpu; lz->n_prompt_done++; }
    else           { lz->cpu_gen += cpu;    lz->n_gen++; }
    lz->stage = -1;
}

static void lz_wait(int on)                 /* conversation: waiting for the next message */
{
    if (lz) { lz->stage = -1; lz->waiting = on; }
}

static void lz_hl(int a, int b)             /* highlight text bytes a..b-1 (0, 0: none) */
{
    if (lz) { lz->hl0 = a; lz->hl1 = b; }
}

static int lz_off(void)                     /* current end of the text */
{
    return lz ? lz->text_len : 0;
}

static void lz_finish(void)
{
    if (lz) { lz->stage = -1; lz->finished = 1; }
}
#endif

#endif
