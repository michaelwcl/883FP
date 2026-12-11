/*
 * toktest.c - checks bpe.h against the Hugging Face tokenizer.
 * Reads MERGES.BIN and TOKTEST.BIN (export_tok.py) from the current folder,
 * encodes every test string and compares the token ids.
 *
 * Usage: ./toktest [-v]     (-v: show every mismatch, not just the first 5)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "bpe.h"

static double cputime(void)
{
    struct timespec t;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    FILE *f;
    uint32_t n, i, nb, ni, k;
    int verbose = argc > 1 && !strcmp(argv[1], "-v"), shown = 0;
    int ok = 0, ascii = 0, ascii_ok = 0, *got;
    long bytes = 0, toks = 0;
    double t = 0, t0;

    if (!bpe_load("MERGES.BIN")) { fprintf(stderr, "ERROR: MERGES.BIN\n"); return 1; }
    f = fopen("TOKTEST.BIN", "rb");
    if (!f || fread(&n, 4, 1, f) != 1) { fprintf(stderr, "ERROR: TOKTEST.BIN\n"); return 1; }
    for (i = 0; i < n; i++) {
        char *s;
        uint32_t *want;
        int m, same, is_ascii = 1;
        if (fread(&nb, 4, 1, f) != 1) break;
        s = malloc(nb + 1);
        if (fread(s, 1, nb, f) != nb || fread(&ni, 4, 1, f) != 1) break;
        want = malloc(ni * 4 + 4);
        got = malloc((nb + 1) * sizeof(int));
        if (fread(want, 4, ni, f) != ni) break;
        s[nb] = 0;

        t0 = cputime();
        m = bpe_encode(s, nb, got, nb + 1);
        t += cputime() - t0;
        bytes += nb;
        toks += m;

        same = m == (int)ni;
        for (k = 0; same && k < ni; k++)
            same = got[k] == (int)want[k];
        for (k = 0; k < nb; k++)
            if ((unsigned char)s[k] >= 0x80) is_ascii = 0;
        ok += same;
        ascii += is_ascii;
        ascii_ok += same && is_ascii;
        if (!same && (verbose || shown < 5)) {
            shown++;
            printf("MISMATCH #%u (%u bytes%s): \"%.60s%s\"\n  want", i, nb, is_ascii ? "" : ", non-ASCII",
                   s, nb > 60 ? "..." : "");
            for (k = 0; k < ni && k < 16; k++) printf(" %u", want[k]);
            printf("%s\n  got ", ni > 16 ? " ..." : "");
            for (k = 0; k < (uint32_t)m && k < 16; k++) printf(" %d", got[k]);
            printf("%s\n", m > 16 ? " ..." : "");
        }
        free(s); free(want); free(got);
    }
    fclose(f);
    printf("toktest: %d of %u strings match exactly (pure ASCII: %d of %d)\n", ok, n, ascii_ok, ascii);
    printf("         %ld bytes -> %ld tokens, %.2f s CPU (%.0f bytes/s)\n",
           bytes, toks, t, t > 0 ? bytes / t : 0.0);
    return ok == (int)n ? 0 : 1;
}
