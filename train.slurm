#!/bin/bash

#SBATCH --job-name=musegan_train  # 作业名称
#SBATCH --partition=gpu3090       # 这里选择 gpu3090 队列，你也可以改为 gpu4090
#SBATCH --qos=4gpus               # 对应文档中 gpu 队列的 QoS，通常是 4gpus
#SBATCH --nodes=1                 # 申请 1 个节点
#SBATCH --ntasks-per-node=1       # 每个节点运行 1 个任务
#SBATCH --cpus-per-task=8         # 每个任务申请 8 个 CPU 核心 (通常 GPU:CPU = 1:4 或 1:8)
#SBATCH --gres=gpu:1              # 申请 1 张 GPU 卡
#SBATCH --output=%j.out           # 标准输出日志文件 (%j 代表 job id)
#SBATCH --error=%j.err            # 错误输出日志文件
#SBATCH --time=48:00:00           # 设置最大运行时间，防止意外超时被杀


source /gpfs/work/int/yuxuanliu2204/miniconda3/bin/activate musegan_env2
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
# 旧版 TF 在 3090 上 cuBLAS 易报错时可保留；TF 2.6+ 一般可去掉
export TF_CUDNN_USE_AUTOTUNE=0

cd /gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN

echo "===== JOB INFO ====="
echo "Job ID: $SLURM_JOB_ID"
echo "Hostname: $(hostname)"
echo "Date: $(date)"
echo "CONDA_PREFIX: $CONDA_PREFIX"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"

echo "===== NVIDIA-SMI ====="
nvidia-smi

echo "===== TENSORFLOW CHECK ====="
python - <<'PY'
import tensorflow as tf
from tensorflow.python.client import device_lib
print("TF version:", tf.__version__)
print("Built with CUDA:", tf.test.is_built_with_cuda())
print("GPU available:", tf.test.is_gpu_available(cuda_only=True))
if tuple(int(x) for x in tf.__version__.split(".")[:2]) < (2, 6):
    print("WARNING: TF<2.6 + CUDA10 在 RTX 3090 上可能 cuBLAS 失败，请运行 scripts/install_tf2_ampere.sh")
for d in device_lib.list_local_devices():
    print(d.name, d.device_type, d.physical_device_desc)
PY

echo "===== TRAIN START ====="

./scripts/run_train.sh "./exp/exp_db_pc_pp_p10_t100_n10/" "0"

echo "===== TRAIN END ====="
echo "Date: $(date)"
