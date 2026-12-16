#!/usr/bin/env bash
# Main-report list (ranks 1-10 per class: MNIST 100, CIFAR-10 100, CIFAR-100 1,000), rejection on,
# followed by the seed-stability runs (seeds 1, 2, 3) of the randomized methods on ranks 5-8.
# Up to 40 jobs at once, 4 threads each, confined to logical CPUs 64-239.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CIFAR_DATA="$HOME/cifar_cpu_200_1215"
PY=~/cifar_cpu_200_1215/cpu/bin/python
mkdir -p results_main10/logs results_seeds/logs
shards() { case "$1:$2" in cifar100:A07) echo 20;; cifar100:A08) echo 10;; cifar100:A06) echo 8;; cifar100:A04) echo 5;;
    cifar100:*) echo 3;; *:A07) echo 6;; *:A08|*:A06) echo 2;; *) echo 1;; esac; }
{
for m in A07 A08 A06 A04 A05 A03 A02 IFGSM A01; do for d in cifar100 cifar10 mnist; do for a in resnet18_narrow vit_conv64 cnn; do
    k=$(shards $d $m); for i in $(seq 1 $k); do echo "main $d $a $m $i $k 42"; done
done; done; done
for s in 1 2 3; do for m in A07 A08 A02; do for d in cifar100 cifar10 mnist; do for a in resnet18_narrow vit_conv64 cnn; do
    case "$d:$m" in cifar100:A07) k=8;; cifar100:A08) k=4;; *:A07) k=2;; *) k=1;; esac
    for i in $(seq 1 $k); do echo "seed $d $a $m $i $k $s"; done
done; done; done; done
} > results_main10/jobs.txt
echo "$(wc -l < results_main10/jobs.txt) jobs"
run() {
    read kind d a m i k s <<< "$1"
    if [ "$kind" = main ]; then root=results_main10; extra="--ranks 0:10"; out="$root/$d/$a/$m/s${i}of${k}"
    else root=results_seeds; extra="--seed $s"; out="$root/seed$s/$d/$a/$m/s${i}of${k}"; fi
    name="${kind}${s}_${d}_${a}_${m}_s${i}of${k}"
    [ -f "$out/result.json" ] && { echo "skip $name"; return 0; }
    rm -rf "$out"
    nice -n 5 "$PY" -B -u -m unified_eval "$d" "$a" --methods "$m" --shard "$i/$k" $extra --out "$out" > "$root/logs/$name.log" 2>&1 \
        && echo "done $name" || echo "FAILED $name"
}
export -f run; export PY
nohup taskset -c 64-239 xargs -a results_main10/jobs.txt -P 40 -I{} bash -c 'run "{}"' > results_main10/launcher.log 2>&1 < /dev/null &
echo "$!" > results_main10/launcher.pid
echo "launcher pid $!"
