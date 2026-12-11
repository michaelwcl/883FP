#!/bin/sh
# GPT-2 (fp16 or 4-bit weights, fp32 math). First run export.py (writes out/; --q4 --out out_q4 for 4-bit).
#   sh build.sh                     build bin/gpt2run (486) and bin/gpt2run_native (laptop check)
#   sh build.sh nc|deploy           ... and copy it with $OUT (default out/) to $DEST (default /data/gpt2)
#   OUT=out_q4 DEST=/data/gpt2q4 sh build.sh nc      the 4-bit export
#   OUT=out_fit DEST=/data/gpt2fit sh build.sh nc    the trimmed fit-in-RAM export (+ EMB.BIN)
#                                   (use nc: GPT2.BIN is 71-250 MB; serial would take days)
set -e
cd "$(dirname "$0")"
CC=${CC:-../../486linux/buildroot/output/host/bin/i486-buildroot-linux-musl-gcc}
OUT=${OUT:-out}
DEST=${DEST:-/data/gpt2}
mkdir -p bin
$CC -O2 -march=i486 -I../tinystories -o bin/gpt2run gpt2run.c -lm
cc -O2 -I../tinystories -o bin/gpt2run_native gpt2run.c -lm
file bin/gpt2run
case $1 in deploy|serial|nc)
    EMB=; [ -f $OUT/EMB.BIN ] && EMB=$OUT/EMB.BIN       # --fit exports only
    [ -f $OUT/MERGES.BIN ] && EMB="$EMB $OUT/MERGES.BIN"  # tokenizer for -p
    sh ../../tools/to486.sh $1 $DEST bin/gpt2run $OUT/VOCAB.BIN $OUT/PROMPT.BIN $OUT/EXPECT.BIN $OUT/GPT2.BIN $EMB ;;
esac
