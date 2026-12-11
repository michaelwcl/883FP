#!/bin/sh
# runall.sh - every model over its whole test file under the visualizer, looping
# forever. Each run is saved as /data/temp/<model>_<date-time>.txt
# Stop: Ctrl+C while a model is running (486 keyboard or terminal).
#   VIZ options: -d 0  no viewing slow-down (MNIST models run at full speed)
#                -w 10 show the last frame 10 s, then go on (no result pages)
VIZ="/data/bin/viz -d 0 -w 10"
out=/data/temp
mkdir -p $out
trap 'echo stopped; exit 130' INT
run() {  # dir name program
    [ -d "$1" ] || { echo "skip $2 (no $1)"; return; }
    f=$out/$2_$(date +%Y%m%d-%H%M%S).txt
    echo "== $2 -> $f"
    (cd "$1" && $VIZ $3) > $f 2>&1
    [ $? -eq 130 ] && { echo "stopped"; exit 130; }
    tail -3 $f
}
pass=1
while true; do
    echo "=== pass $pass  $(date)"
    run /data/mnist_cnn          cnnv0    ./cnn
    run /data/lenet5             lenet5   ./lenet5
    run /data/cifar100/minivgg   minivgg  ./cnnrun
    run /data/cifar100/resnet20  resnet20 ./cnnrun
    pass=$((pass + 1))
done
