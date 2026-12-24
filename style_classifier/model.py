"""四小节五轨钢琴卷上的风格分类器。

结构对应 Kim 等、Kong 等使用的时间—音高卷积：先把 (4, 48, 84, C)
拼成 (192, 84, C)，再做卷积。C 由 view 决定，不加载古典作曲家权重。
"""
from tensorflow.keras import layers, models

from piano_roll import BARS, N_PITCH, STEPS_PER_BAR


def channels_for_view(view):
    if view == "all":
        return 5
    if view == "piano":
        return 1
    if view == "other":
        return 4
    raise ValueError("view must be all, piano, or other")


def select_channels(phrase, view):
    if view == "all":
        return phrase
    if view == "piano":
        return phrase[..., 4:5]
    if view == "other":
        return phrase[..., :4]
    raise ValueError("view must be all, piano, or other")


def build_classifier(n_classes, view):
    channels = channels_for_view(view)
    inputs = layers.Input(shape=(BARS, STEPS_PER_BAR, N_PITCH, channels))
    rolled = layers.Reshape((BARS * STEPS_PER_BAR, N_PITCH, channels))(inputs)
    net = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(rolled)
    net = layers.MaxPool2D((4, 2))(net)
    net = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(net)
    net = layers.MaxPool2D((2, 2))(net)
    net = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(net)
    net = layers.GlobalAveragePooling2D()(net)
    net = layers.Dense(64, activation="relu")(net)
    net = layers.Dropout(0.3)(net)
    outputs = layers.Dense(n_classes, activation="softmax")(net)
    model = models.Model(inputs, outputs, name="style_cnn_{0}".format(view))
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
