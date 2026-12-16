#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
PYTHON="${PYTHON:-$HOME/cifar_cpu_200_1215/cpu/bin/python}"
"$PYTHON" -c 'import torch; assert torch.version.cuda is None; print(torch.__version__)'
mkdir -p runs
i=16
for arch in cnn resnet18_narrow vit_conv64; do
  dir="runs/$arch"
  mkdir -p "$dir"
  if [[ ! -f "$dir/evaluation.json" ]] && flock -n "$dir/job.lock" true; then
    nohup flock -n -F "$dir/job.lock" nice -n 5 taskset -c "$i-$((i+7))" "$PYTHON" -u train200.py "$arch" >> "$dir/train.log" 2>&1 </dev/null &
    echo "$!" > "$dir/pid"
    echo "$arch pid=$! cores=$i-$((i+7))"
  fi
  i=$((i+16))
done
