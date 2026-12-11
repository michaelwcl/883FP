#!/bin/sh
# Cross-compile cnnrun for the 486.
#   sh build.sh                  build only
#   sh build.sh deploy minivgg   build + copy cnnrun and out_minivgg/ to /data/cifar100/minivgg
#   sh build.sh serial minivgg   the same over the serial line (see tools/to486.sh)
set -e
cd "$(dirname "$0")"
CC=${CC:-../../486linux/buildroot/output/host/bin/i486-buildroot-linux-musl-gcc}

mkdir -p bin
$CC -O2 -march=i486 -I../../viz -o bin/cnnrun cnnrun.c
file bin/cnnrun

case $1 in deploy|serial|nc)
    m=${2:?usage: sh build.sh deploy|serial <minivgg|resnet20>}
    cp ../../data/cifar100/fine_label_names.txt out_$m/LABELS.TXT
    sh ../../tools/to486.sh $1 /data/cifar100/$m bin/cnnrun out_$m/MODEL.BIN out_$m/TEST.BIN \
        out_$m/EXPECT.BIN out_$m/LABELS.TXT ;;
esac
