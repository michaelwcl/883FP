#!/bin/sh
# Cross-compile lenet5 for the 486 (Buildroot i486 musl gcc).
# "sh build.sh deploy" also copies the binary and data to the 486
# ("sh build.sh serial": the same over the serial line, see tools/to486.sh).
set -e
cd "$(dirname "$0")"
CC=${CC:-../../486linux/buildroot/output/host/bin/i486-buildroot-linux-musl-gcc}

mkdir -p out
$CC -O2 -march=i486 -I../../viz -o out/lenet5 lenet5.c
file out/lenet5

case $1 in deploy|serial|nc) sh ../../tools/to486.sh $1 /data/lenet5 out/* ;; esac
