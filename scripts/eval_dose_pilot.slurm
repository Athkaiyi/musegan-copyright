#!/bin/bash
# [dose-fix] 先导训练全部成功后再生成。参照是同一训练种子的 0% 模型。
#SBATCH --job-name=musegan_dose_eval
#SBATCH --partition=gpu3090
#SBATCH --qos=4gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --output=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/exp/dose_pilot/slurm_logs/%j_eval.out
#SBATCH --error=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/exp/dose_pilot/slurm_logs/%j_eval.err
#SBATCH --time=16:00:00

set -euo pipefail

ROOT=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN

source /gpfs/work/int/yuxuanliu2204/miniconda3/bin/activate musegan_env2
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export TF_CUDNN_USE_AUTOTUNE=0
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
export MPLBACKEND=Agg
export MUSEGAN_DOSE_MANIFEST="${ROOT}/exp/dose_pilot/experiment_manifest.json"
export MUSEGAN_DOSE_EVAL_ROOT="${ROOT}/step2_dose_pilot_eval"

cd "$ROOT"
echo "===== DOSE EVAL START $(date) ====="
python step2_generation_eval/eval_dose_pilot.py
echo "===== DOSE EVAL END $(date) ====="
