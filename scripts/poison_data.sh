#!/usr/bin/env bash
# 对整首 MIDI 做有界限扰动。需要 musegan_env2，因为 pretty_midi 在这个环境里。
# 输入应是保留了 MD5 文件名的 MASD MIDI，不要再用 data/clean_10pct，
# 也不要再调用 src/mix_phrases.py。
# 扰动之后用 musicbert_env 运行 scripts/score_protect_style.sh。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}/.."
PYTHON_SCRIPT="${PROJECT_ROOT}/src/poison_data.py"
INPUT_DIR="${PROJECT_ROOT}/data/masd_midi"
RATIO="${RATIO:-0.10}"
SEED="${SEED:-0}"
MASK_PITCHES="${MASK_PITCHES:-}"
MASK_HZ="${MASK_HZ:-}"
RATIO_TAG="${RATIO/./p}"
OUTPUT_DIR="${PROJECT_ROOT}/data/protect_r${RATIO_TAG}_s${SEED}"

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x /gpfs/work/int/yuxuanliu2204/miniconda3/envs/musegan_env2/bin/python ]]; then
    PYTHON="/gpfs/work/int/yuxuanliu2204/miniconda3/envs/musegan_env2/bin/python"
  else
    PYTHON="python"
  fi
fi

if [[ ! -d "${INPUT_DIR}" ]]; then
  echo "还没有 MASD 的 MIDI 目录: ${INPUT_DIR}"
  echo "不要对旧的乐句数组或 data/clean_10pct 运行这个脚本。"
  exit 1
fi

"${PYTHON}" "${PYTHON_SCRIPT}" batch \
  --input_dir "${INPUT_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --ratio "${RATIO}" \
  --mask-pitches "${MASK_PITCHES}" \
  --mask-hz "${MASK_HZ}" \
  --seed "${SEED}" \
  --manifest "${OUTPUT_DIR}_manifest.json"
