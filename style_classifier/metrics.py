"""不依赖 sklearn 的宏平均 F1、多数类基线和分布距离。"""
import numpy as np


def macro_f1(y_true, y_pred, n_classes):
    scores = []
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    for label in range(n_classes):
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))
        if tp + fp == 0 or tp + fn == 0:
            scores.append(0.0)
            continue
        precision = float(tp) / float(tp + fp)
        recall = float(tp) / float(tp + fn)
        if precision + recall == 0:
            scores.append(0.0)
        else:
            scores.append(2.0 * precision * recall / (precision + recall))
    return float(np.mean(scores))


def majority_label(y_train):
    y_train = np.asarray(y_train)
    counts = np.bincount(y_train.astype(int))
    return int(np.argmax(counts))


def l1_distance(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    return float(np.abs(left - right).sum())


def mean_entropy(probabilities):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    clipped = np.clip(probabilities, 1e-8, 1.0)
    return float(np.mean(-np.sum(clipped * np.log(clipped), axis=1)))
