#!/bin/bash
# [dose-fix] 剂量先导：固定 5 音旋律，替换比例 0/5/10/20%，每个比例 2 个训练种子。
# 总乐句数保持 28061。不覆盖 exp/trackfix。
#SBATCH --job-name=musegan_dose_pilot
#SBATCH --partition=gpu3090
#SBATCH --qos=4gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --array=0-3
#SBATCH --output=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/exp/dose_pilot/slurm_logs/%A_%a.out
#SBATCH --error=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/exp/dose_pilot/slurm_logs/%A_%a.err
#SBATCH --time=20:00:00

set -euo pipefail

EXPS=(
  dose_fixed_r00_s0
  dose_fixed_r05_s0
  dose_fixed_r10_s0
  dose_fixed_r20_s0
  dose_fixed_r00_s1
  dose_fixed_r05_s1
  dose_fixed_r10_s1
  dose_fixed_r20_s1
)

ROOT=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN
START=$((SLURM_ARRAY_TASK_ID * 2))

source /gpfs/work/int/yuxuanliu2204/miniconda3/bin/activate musegan_env2
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export TF_CUDNN_USE_AUTOTUNE=0

cd "$ROOT"
echo "Job ID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "Hostname: $(hostname)"
echo "Date: $(date)"
nvidia-smi

for OFFSET in 0 1; do
  EXP_NAME="${EXPS[$((START + OFFSET))]}"
  EXP_DIR="$ROOT/exp/dose_pilot/$EXP_NAME"
  echo "===== TRAIN $EXP_NAME $(date) ====="
  echo "----- parameter header -----"
  head -n 24 "$EXP_DIR/config.yaml"
  ./scripts/run_train.sh "$EXP_DIR" "0"
  echo "===== TRAIN END $EXP_NAME $(date) ====="
done
