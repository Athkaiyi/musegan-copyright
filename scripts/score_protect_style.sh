#!/usr/bin/env bash
# 用第 2 折 MusicBERT 比较同名 MIDI。需要 musicbert_env，不要用 musegan_env2。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}/.."

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x /gpfs/work/int/yuxuanliu2204/miniconda3/envs/musicbert_env/bin/python ]]; then
    PYTHON="/gpfs/work/int/yuxuanliu2204/miniconda3/envs/musicbert_env/bin/python"
  else
    PYTHON="python"
  fi
fi

if [[ $# -lt 2 ]]; then
  echo "用法: $0 CLEAN_DIR POISON_DIR [额外参数]"
  exit 1
fi

CLEAN_DIR="$1"
POISON_DIR="$2"
shift 2
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
export PYTORCH_FAIRSEQ_CACHE="${PYTORCH_FAIRSEQ_CACHE:-/gpfs/home/int/yuxuanliu2204/.cache/torch/pytorch_fairseq}"
"${PYTHON}" "${PROJECT_ROOT}/scripts/score_protect_style.py" \
  --clean-dir "${CLEAN_DIR}" \
  --poison-dir "${POISON_DIR}" \
  "$@"
