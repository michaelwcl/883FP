#!/bin/sh
# Chat model engine. First: python export.py (writes out/base/486/).
#   sh build.sh                 build bin/chatrun (486) and bin/chatrun_native (laptop check)
#   sh build.sh nc|deploy base  ... and copy it with out/base/486/ to /data/chat/base on the 486
set -e
cd "$(dirname "$0")"
CC=${CC:-../../486linux/buildroot/output/host/bin/i486-buildroot-linux-musl-gcc}
INC="-I../tinystories -I../../viz"
mkdir -p bin
$CC -O2 -march=i486 $INC -o bin/chatrun chatrun.c -lm
$CC -O2 -march=i486 -I../tinystories -o bin/toktest ../tinystories/toktest.c
cc -O2 $INC -o bin/chatrun_native chatrun.c -lm
file bin/chatrun
case $1 in deploy|serial|nc)
    m=${2:?usage: sh build.sh nc|deploy|serial <model name, e.g. base>}
    d=out/$m/486
    sh ../../tools/to486.sh $1 /data/chat/$m bin/chatrun bin/toktest $d/MODEL.BIN $d/VOCAB.BIN \
        $d/MERGES.BIN $d/TOKTEST.BIN $d/PROMPT.BIN $d/EXPECT.BIN ;;
esac
