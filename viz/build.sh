#!/bin/sh
# Cross-compile the visualizers for the 486: viz (CNNs, Mode X) and llmviz (LLMs, text mode).
# "sh build.sh nc|deploy|serial" also copies both to /data/bin on the 486 (see tools/to486.sh).
set -e
cd "$(dirname "$0")"
CC=${CC:-../486linux/buildroot/output/host/bin/i486-buildroot-linux-musl-gcc}
mkdir -p bin
$CC -O2 -march=i486 -o bin/viz viz.c vga.c -lm
$CC -O2 -march=i486 -o bin/llmviz llmviz.c vga.c -lm
file bin/viz bin/llmviz
case $1 in deploy|serial|nc) sh ../tools/to486.sh $1 /data/bin bin/viz bin/llmviz ;; esac
