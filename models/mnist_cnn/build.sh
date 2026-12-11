#!/bin/sh
# Cross-compile CNN v0 for the 486 (Linux); the DOS build is build_dos.sh.
# "sh build.sh deploy" also copies it and the test data (from dos/) to /data/mnist_cnn
# ("sh build.sh serial": the same over the serial line, see tools/to486.sh).
set -e
cd "$(dirname "$0")"
CC=${CC:-../../486linux/buildroot/output/host/bin/i486-buildroot-linux-musl-gcc}

mkdir -p linux
$CC -O2 -march=i486 -I../../viz -o linux/cnn cnn.c
file linux/cnn

case $1 in deploy|serial|nc)
    sh ../../tools/to486.sh $1 /data/mnist_cnn linux/cnn dos/WEIGHTS.BIN dos/TEST_IMG.IDX dos/TEST_LBL.IDX dos/EXPECT.BIN ;;
esac
