#!/bin/bash
#SBATCH --job-name=protect_s1
#SBATCH --partition=sat3090
#SBATCH --qos=sat4gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --nodelist=gpu3090n7
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=4-00:00:00
#SBATCH --output=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/exp/protect_dose/slurm_logs/%j.out
#SBATCH --error=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/exp/protect_dose/slurm_logs/%j.err

# 种子 1 的 0% 已经训完。即使它超过 80%，也继续训 5/10/20%，并与原来的 200 首比较。
export PROTECT_SEED=1
export SKIP_R00_TRAIN=1
export CONTINUE_IF_COLLAPSED=1
bash /gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/scripts/run_protect_experiment.sh
