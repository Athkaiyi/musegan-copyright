#!/bin/bash
#SBATCH --job-name=protect_continue
#SBATCH --partition=gpu3090
#SBATCH --qos=4gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/exp/protect_dose/slurm_logs/%j.out
#SBATCH --error=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/exp/protect_dose/slurm_logs/%j.err

export SKIP_R00_TRAIN=1
bash /gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/scripts/run_protect_experiment.sh
