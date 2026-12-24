# -*- coding: utf-8 -*-
"""在 TensorFlow 2.x（CUDA 11）上以 TF1 图模式运行 MuseGAN。

RTX 30/40 系（Ampere+）在 TensorFlow 1.15 + CUDA 10 上会出现 CUBLAS_STATUS_EXECUTION_FAILED；
须在构建计算图之前导入本模块并配合 TF2 + 对应 CUDA 的 pip 轮子使用。"""
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()
