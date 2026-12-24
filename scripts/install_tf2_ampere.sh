#!/bin/bash
# MuseGAN 在 RTX 30/40 系 GPU 上需 TensorFlow 2.6+（CUDA 11），勿再用 tensorflow-gpu 1.15。
set -euo pipefail
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" > /dev/null && pwd )"
cd "$DIR/.."
if ! command -v conda >/dev/null 2>&1; then
  echo "请先加载 conda（例如 source ~/miniconda3/etc/profile.d/conda.sh）" >&2
  exit 1
fi
# shellcheck source=/dev/null
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate musegan_env
pip uninstall -y tensorflow-gpu tensorflow-estimator 2>/dev/null || true
pip install -U 'tensorflow==2.6.2' 'tensorboard~=2.6' 'protobuf>=3.9.2,<4'
python - <<'PY'
import tensorflow as tf
print("TensorFlow:", tf.__version__)
print("GPU built:", tf.test.is_built_with_cuda())
PY
