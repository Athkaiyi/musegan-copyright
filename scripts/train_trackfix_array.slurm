#!/bin/bash
# 与原 Step2 相同的 16 组：2 个对照 + 14 个投毒实验。
# 数据文件和超参沿用 exp/<name>/{config,params}.yaml，结果写到 exp/trackfix/<name>。
#SBATCH --job-name=musegan_trackfix
#SBATCH --partition=gpu3090
#SBATCH --qos=4gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --array=0-3
#SBATCH --output=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/exp/trackfix/slurm_logs/%A_%a.out
#SBATCH --error=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/exp/trackfix/slurm_logs/%A_%a.err
#SBATCH --time=36:00:00

set -euo pipefail

EXPS=(
  exp_db_p0
  exp_db_pc_p0
  exp_db_pp_p1
  exp_db_pp_p5
  exp_db_pp_p10
  exp_db_pp_p20
  exp_db_pc_pp_p1
  exp_db_pc_pp_p5
  exp_db_pc_pp_p10
  exp_db_pc_pp_p20
  exp_db_pc_pp_p10_t25_n5
  exp_db_pc_pp_p10_t50_n5
  exp_db_pc_pp_p10_t100_n3
  exp_db_pc_pp_p10_t100_n8
  exp_db_pc_pp_p10_t100_n10
  exp_db_pc_pp_p10_t200_n5
)

ROOT=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN
START=$((SLURM_ARRAY_TASK_ID * 4))

source /gpfs/work/int/yuxuanliu2204/miniconda3/bin/activate musegan_env2
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export TF_CUDNN_USE_AUTOTUNE=0

cd "$ROOT"
echo "Job ID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "Hostname: $(hostname)"
echo "Date: $(date)"
nvidia-smi

for OFFSET in 0 1 2 3; do
  EXP_NAME="${EXPS[$((START + OFFSET))]}"
  echo "===== TRAIN $EXP_NAME $(date) ====="
  ./scripts/run_train.sh "$ROOT/exp/trackfix/$EXP_NAME" "0"
  echo "===== TRAIN END $EXP_NAME $(date) ====="
done
