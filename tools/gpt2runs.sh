#!/bin/sh
# gpt2runs.sh - the paper's GPT-2 small runs on the 486 (64MB boot), logged to /data/temp
out=/data/temp
snap() { echo "--- $1"; free; grep -E '^(pgpgin|pswpin) ' /proc/vmstat; }
run() {  # dir name args
    f=$out/gpt2_$2.txt
    sync; echo 3 > /proc/sys/vm/drop_caches
    { echo "== $2: cd $1 && ./gpt2run $3"; date; uname -r; grep -m1 'model name' /proc/cpuinfo
      snap before; (cd $1 && ./gpt2run $3) 2>&1; snap after; date; } > $f 2>&1
}
run /data/gpt2q4  q4_paged  "-v 2"
run /data/gpt2fit fit_plain "-v -s"
run /data/gpt2fit fit_fast  "-v"
date > $out/gpt2_done.txt
