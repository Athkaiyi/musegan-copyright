#!/bin/bash
# 用官方 eval_genre.py 逐折评测。脚本内部 n_folds=1，所以折号在这里代入。
# 须先激活 musicbert_env，并且每折的官方微调权重已经存在。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MB="${ROOT}/third_party/muzic/musicbert"
TAG="${1:-checkpoint_last_musicbert_small}"

cd "${MB}"
for fold in 0 1 2 3 4; do
  ckpt="checkpoints/checkpoint_last_genre_masd_${fold}_${TAG}.pt"
  test -f "${ckpt}"
  echo "===== fold ${fold} ====="
  python -u eval_genre.py "${ckpt}" "masd_data_bin/${fold}"
done
