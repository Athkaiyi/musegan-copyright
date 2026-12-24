#!/bin/bash
# MusicBERT 使用单独环境。不要装进 musegan_env2（Python 3.6 / TensorFlow）。
set -euo pipefail

CONDA_BASE="/gpfs/work/int/yuxuanliu2204/miniconda3"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda create -y -n musicbert_env python=3.8
conda activate musicbert_env
pip install "torch==1.10.2+cu113" -f https://download.pytorch.org/whl/cu113/torch_stable.html
pip install "git+https://github.com/pytorch/fairseq@336942734c85791a90baa373c212d27e7c722662#egg=fairseq"
pip install miditoolkit scikit-learn numpy
python - << 'PY'
import fairseq
import torch
print("fairseq", fairseq.__version__)
print("torch", torch.__version__)
PY
