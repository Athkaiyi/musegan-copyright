#!/bin/bash
# 在计算节点本地盘上跑官方预处理、五折微调和 eval_genre.py。
# 官方 musicbert/ 目录里的模型代码不做修改。
set -euo pipefail

ROOT="/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN"
SRC="${ROOT}/third_party/muzic/musicbert"
RESULT="${ROOT}/results/musicbert_masd"
PRETRAINED="${SRC}/checkpoints/checkpoint_last_musicbert_small.pt"
WORK="/tmp/${USER}_musicbert_${SLURM_JOB_ID:-manual}"

source /gpfs/work/int/yuxuanliu2204/miniconda3/etc/profile.d/conda.sh
conda activate musicbert_env
export PYTORCH_FAIRSEQ_CACHE="/gpfs/home/int/yuxuanliu2204/.cache/torch/pytorch_fairseq"
python - <<'PY'
import requests
from fairseq.data.encoders.gpt2_bpe import GPT2BPE, GPT2BPEConfig
GPT2BPE(GPT2BPEConfig())
print("MUSICBERT_ENV_OK", requests.__version__)
PY
mkdir -p "${RESULT}" "${WORK}/musicbert/checkpoints"
cp -a "${SRC}/." "${WORK}/musicbert/"
rm -rf "${WORK}/musicbert/checkpoints"
mkdir -p "${WORK}/musicbert/checkpoints"
cp "${PRETRAINED}" "${WORK}/musicbert/checkpoints/"

python "${ROOT}/scripts/build_masd_zip.py" \
  "${ROOT}/data/musicbert/lmd_full.tar.gz" \
  "${ROOT}/data/musicbert/midi_genre_map.json" \
  "${WORK}/lmd_full.zip"

cd "${WORK}/musicbert"
ln -sfn "${ROOT}/data/musicbert/midi_genre_map.json" midi_genre_map.json
printf 'masd\n%s\n1000\n' "${WORK}/lmd_full.zip" | python -u gen_genre.py
bash binarize_genre.sh masd

for fold in 0 1 2 3 4; do
  bash train_genre.sh masd 25 "${fold}" checkpoints/checkpoint_last_musicbert_small.pt
  suffix="genre_masd_${fold}_checkpoint_last_musicbert_small"
  for kind in best last; do
    ckpt="checkpoints/checkpoint_${kind}_${suffix}.pt"
    if [[ -f "${ckpt}" ]]; then
      cp -f "${ckpt}" "${RESULT}/"
      echo "===== eval ${kind} fold ${fold} ====="
      python -u eval_genre.py "${ckpt}" "masd_data_bin/${fold}" \
        | tee "${RESULT}/fold_${fold}_${kind}.log"
    fi
  done
done

echo "MASD_CLEAN_DONE"
