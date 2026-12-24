#!/bin/bash
#SBATCH --job-name=musicbert_masd
#SBATCH --partition=gpu3090
#SBATCH --qos=4gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=72:00:00
#SBATCH --output=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/results/musicbert_masd/slurm_%j.out
#SBATCH --error=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/results/musicbert_masd/slurm_%j.err

bash /gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/scripts/run_musicbert_masd_job.sh
