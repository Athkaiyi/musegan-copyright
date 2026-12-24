#!/bin/bash
# 调用官方 gen_genre.py 和 binarize_genre.sh。不改分类器。
# 须先激活 musicbert_env。工作目录会切到官方代码目录。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MB="${ROOT}/third_party/muzic/musicbert"
DATA="${ROOT}/data/musicbert"
ZIP="${1:-${DATA}/lmd_full.zip}"
SEQ_LEN="${2:-1000}"

test -f "${ZIP}"
test -f "${DATA}/midi_genre_map.json"
command -v fairseq-preprocess >/dev/null

cd "${MB}"
ln -sfn "${DATA}/midi_genre_map.json" midi_genre_map.json
if [[ -e masd_data_raw || -e masd_data_bin ]]; then
  echo "masd_data_raw 或 masd_data_bin 已存在。官方脚本遇到已有目录会直接退出。"
  exit 1
fi

printf 'masd\n%s\n%s\n' "${ZIP}" "${SEQ_LEN}" | python -u gen_genre.py
bash binarize_genre.sh masd
echo "prepared ${MB}/masd_data_bin"
