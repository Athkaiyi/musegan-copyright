#!/bin/bash

set -e

export PYTHONPATH="$(pwd):$PYTHONPATH"

# [track-fix] 使用 evaluation.py 的默认钢琴内容轨（下标 4），不再合并全部音轨
python src/evaluation.py \
  --ref_dir exp/new_clean_test/results/inference/split_midis/fake_x_bernoulli_sampling \
  --gen_dir exp/new_poison_test/results/inference/split_midis/fake_x_bernoulli_sampling \
  --output_dir exp/new_clean_test/results/inference/evaluation