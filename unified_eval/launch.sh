#!/usr/bin/env bash
# Unified evaluation: 3 datasets x 3 models x 9 methods. Heavy CIFAR-100 searches are sharded.
# Up to 32 jobs at once, 4 threads each, confined to logical CPUs 64-191.
set -euo pipefail
cd "$(dirname "$0")/.."   # repository root; on the server this script sat at the root
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CIFAR_DATA="$HOME/cifar_cpu_200_1215"
PY=~/cifar_cpu_200_1215/cpu/bin/python
mkdir -p results/logs
jobs=()
shards() { case "$1:$2" in cifar100:A07) echo 8;; cifar100:A08) echo 4;; cifar100:A06) echo 3;; cifar100:A04) echo 2;; *:A07) echo 2;; *) echo 1;; esac; }
for m in A07 A08 A06 A04 A05 A03 A02 IFGSM A01; do for d in cifar100 cifar10 mnist; do for a in resnet18_narrow vit_conv64 cnn; do
    k=$(shards $d $m); for i in $(seq 1 $k); do jobs+=("$d $a $m $i $k"); done
done; done; done
printf '%s\n' "${jobs[@]}" > results/jobs.txt
echo "$(wc -l < results/jobs.txt) jobs"
run() {
    read d a m i k <<< "$1"
    name="${d}_${a}_${m}_s${i}of${k}"; out="results/$d/$a/$m/s${i}of${k}"
    [ -f "$out/result.json" ] && { echo "skip $name"; return 0; }
    rm -rf "$out"
    nice -n 5 "$PY" -B -u -m unified_eval "$d" "$a" --methods "$m" --shard "$i/$k" --out "$out" > "results/logs/$name.log" 2>&1 \
        && echo "done $name" || echo "FAILED $name"
}
export -f run; export PY
nohup taskset -c 64-191 xargs -a results/jobs.txt -P 32 -I{} bash -c 'run "{}"' > results/launcher.log 2>&1 < /dev/null &
echo "$!" > results/launcher.pid
echo "launcher pid $!"
