#!/usr/bin/env bash
# Supplement: rejection disabled, goals U/T only. Up to 12 jobs, 4 threads each, CPUs 192-239.
set -euo pipefail
cd "$(dirname "$0")/.."   # repository root
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CIFAR_DATA="$HOME/cifar_cpu_200_1215"
PY=~/cifar_cpu_200_1215/cpu/bin/python
R=results_noreject; mkdir -p $R/logs
jobs=()
shards() { case "$1:$2" in cifar100:A07) echo 6;; cifar100:A08) echo 3;; cifar100:A06) echo 2;; *) echo 1;; esac; }
for m in A07 A08 A06 A04 A05 A03 A02 IFGSM A01; do for d in cifar100 cifar10 mnist; do for a in resnet18_narrow vit_conv64 cnn; do
    k=$(shards $d $m); for i in $(seq 1 $k); do jobs+=("$d $a $m $i $k"); done
done; done; done
printf '%s\n' "${jobs[@]}" > $R/jobs.txt
echo "$(wc -l < $R/jobs.txt) jobs"
run() {
    read d a m i k <<< "$1"
    name="${d}_${a}_${m}_s${i}of${k}"; out="$R/$d/$a/$m/s${i}of${k}"
    [ -f "$out/result.json" ] && { echo "skip $name"; return 0; }
    rm -rf "$out"
    nice -n 5 "$PY" -B -u -m unified_eval "$d" "$a" --no-reject --methods "$m" --shard "$i/$k" --out "$out" > "$R/logs/$name.log" 2>&1 \
        && echo "done $name" || echo "FAILED $name"
}
export -f run; export PY R
nohup taskset -c 192-239 xargs -a $R/jobs.txt -P 12 -I{} bash -c 'run "{}"' > $R/launcher.log 2>&1 < /dev/null &
echo "$!" > $R/launcher.pid
echo "launcher pid $!"
