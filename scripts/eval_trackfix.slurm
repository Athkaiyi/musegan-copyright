#!/bin/bash
# 在 trackfix 的 16 组训练完成后，按钢琴内容轨（evaluation.py 默认下标 4）生成并评估。
#SBATCH --job-name=musegan_trackfix_eval
#SBATCH --partition=gpu3090
#SBATCH --qos=4gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --output=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/exp/trackfix/slurm_logs/%j_eval.out
#SBATCH --error=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/exp/trackfix/slurm_logs/%j_eval.err
#SBATCH --time=24:00:00

set -euo pipefail

ROOT=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN

source /gpfs/work/int/yuxuanliu2204/miniconda3/bin/activate musegan_env2
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export TF_CUDNN_USE_AUTOTUNE=0
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export MPLBACKEND=Agg
export MUSEGAN_EXP_ROOT="${ROOT}/exp/trackfix"
export MUSEGAN_STEP2_ROOT="${ROOT}/step2_trackfix_eval"
export MUSEGAN_STEP3_ROOT="${ROOT}/step3_trackfix_eval"

cd "$ROOT"
echo "===== STEP2 START $(date) ====="
python step2_generation_eval/pipeline_step2_nopandas.py
echo "===== STEP3 START $(date) ====="
python step3_protected_eval/run_step3_pipeline.py
python step3_protected_eval/finalize_step3_deliverables.py
python step3_protected_eval/generate_qualitative_pianoroll.py
echo "===== EVAL END $(date) ====="
