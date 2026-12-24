"""Simplified discriminator for smaller input shape [4,12,84,5]."""
from musegan import tf_setup  # noqa: F401
import tensorflow.compat.v1 as tf
from ..ops import (
    conv_layer, linear_layer, ACTIVATION, CONV_KERNEL_INITIALIZER, norm
)

def __call__(self, x, y=None, reuse=False):
    """Build the discriminator graph for shape [4,12,84,5]."""
    with tf.variable_scope('Discriminator', reuse=reuse):
        # Condition
        h = x
        if y is not None:
            h = tf.concat([h, y], -1)
        
        # Shared network - 使用更小的卷积核和步长
        with tf.variable_scope('shared'):
            # 第1层: 使用较小的卷积核
            h = conv_layer(h, 128, (2, 1, 6), (2, 1, 6))  # 输出: [?,2,12,14,128]
            
            # 第2层: 进一步下采样
            h = conv_layer(h, 256, (2, 2, 3), (2, 2, 3))  # 输出: [?,1,6,5,256]
            
            # 第3层: 最后的卷积，使用1x1x1避免维度问题
            h = conv_layer(h, 512, (1, 1, 1), (1, 1, 1))  # 输出: [?,1,6,5,512]
        
        # Flatten
        h = tf.reshape(h, [tf.shape(h)[0], -1])
        
        # Private network
        with tf.variable_scope('private'):
            h = linear_layer(h, 1024)
            h = linear_layer(h, 1, activation_fn=None)
        
        return h

# 导出函数
default = __call__
