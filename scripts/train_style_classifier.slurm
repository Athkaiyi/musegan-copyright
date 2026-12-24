#!/bin/bash
# 风格分类器先导：解压已筛选的 LMD MIDI，切乐句，训练 all/piano/other 三个冻结模型，再给剂量先导打分。
#SBATCH --job-name=style_clf
#SBATCH --partition=gpu3090
#SBATCH --qos=4gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --output=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/style_classifier/runs/slurm_%j.out
#SBATCH --error=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/style_classifier/runs/slurm_%j.err
#SBATCH --time=12:00:00

set -euo pipefail

ROOT=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN
DATA="$ROOT/data/style_classifier"
PY=/gpfs/work/int/yuxuanliu2204/miniconda3/envs/musegan_env2/bin/python

source /gpfs/work/int/yuxuanliu2204/miniconda3/bin/activate musegan_env2
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export TF_CUDNN_USE_AUTOTUNE=0
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"

cd "$ROOT"
mkdir -p "$ROOT/style_classifier/runs"
echo "===== STYLE CLF START $(date) ====="

if [ ! -f "$DATA/extract_done" ]; then
  tar -xzf "$DATA/lmd-matched.tar.gz" -C "$DATA" -T "$DATA/labels/extract_members.txt"
  touch "$DATA/extract_done"
fi

"$PY" style_classifier/build_dataset.py \
  --midi-dir "$DATA/lmd_matched" \
  --labels "$DATA/labels/masd_song_label.csv" \
  --output-dir "$ROOT/style_classifier/data/lpd_phrases" \
  --id-mode parent \
  --max-phrases-per-song 8 \
  --min-songs-per-class 8 \
  --seed 0

for view in all piano other; do
  "$PY" style_classifier/train.py \
    --data-dir "$ROOT/style_classifier/data/lpd_phrases" \
    --output-dir "$ROOT/style_classifier/runs/${view}" \
    --view "$view" \
    --epochs 20 \
    --batch-size 32 \
    --seed 0
  "$PY" style_classifier/score_generations.py \
    --model-dir "$ROOT/style_classifier/runs/${view}" \
    --manifest "$ROOT/exp/dose_pilot/experiment_manifest.json" \
    --generated-root "$ROOT/step2_dose_pilot_eval/generated" \
    --output "$ROOT/style_classifier/runs/${view}/dose_scores.csv" \
    --seed 0
done

echo "===== STYLE CLF END $(date) ====="
