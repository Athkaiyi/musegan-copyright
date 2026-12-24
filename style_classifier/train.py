"""按歌曲划分训练风格分类器，并保存真实测试集的平均风格概率。

训练结束后模型即冻结。生成 MIDI 不参与训练，也不用来挑选类别。
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from tensorflow.keras.callbacks import EarlyStopping

from metrics import macro_f1, majority_label
from model import build_classifier, select_channels


def split_songs(meta, labels, seed):
    songs = {}
    for row, label in zip(meta, labels):
        songs[row["song_id"]] = int(label)
    by_label = defaultdict(list)
    for song_id, label in songs.items():
        by_label[label].append(song_id)
    rng = np.random.RandomState(seed)
    assigned = {}
    for label, song_ids in by_label.items():
        order = list(song_ids)
        rng.shuffle(order)
        n = len(order)
        if n < 3:
            raise SystemExit("风格 {0} 只有 {1} 首歌，无法分成训练、验证、测试。".format(label, n))
        n_train = max(1, int(round(0.70 * n)))
        n_val = max(1, int(round(0.15 * n)))
        if n_train + n_val >= n:
            n_train = n - 2
            n_val = 1
        for song_id in order[:n_train]:
            assigned[song_id] = "train"
        for song_id in order[n_train:n_train + n_val]:
            assigned[song_id] = "val"
        for song_id in order[n_train + n_val:]:
            assigned[song_id] = "test"
    return assigned


def subset(phrases, labels, meta, assigned, part, view):
    indexes = [i for i, row in enumerate(meta) if assigned[row["song_id"]] == part]
    data = select_channels(phrases[indexes], view).astype(np.float32)
    target = labels[indexes]
    return data, target


def main():
    parser = argparse.ArgumentParser(description="Train one frozen style view.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--view", choices=["all", "piano", "other"], default="all")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    phrases = np.load(str(args.data_dir / "phrases.npy"))
    labels = np.load(str(args.data_dir / "labels.npy"))
    meta = json.loads((args.data_dir / "meta.json").read_text(encoding="utf-8"))
    label_map = json.loads((args.data_dir / "label_map.json").read_text(encoding="utf-8"))
    n_classes = len(label_map["index_to_label"])
    assigned = split_songs(meta, labels, args.seed)
    train_x, train_y = subset(phrases, labels, meta, assigned, "train", args.view)
    val_x, val_y = subset(phrases, labels, meta, assigned, "val", args.view)
    test_x, test_y = subset(phrases, labels, meta, assigned, "test", args.view)

    model = build_classifier(n_classes, args.view)
    counts = np.bincount(train_y, minlength=n_classes).astype(np.float32)
    weights = {index: float(len(train_y) / (n_classes * max(count, 1.0))) for index, count in enumerate(counts)}
    model.fit(
        train_x,
        train_y,
        validation_data=(val_x, val_y),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=weights,
        callbacks=[EarlyStopping(patience=3, restore_best_weights=True)],
        verbose=2,
    )
    test_prob = model.predict(test_x, batch_size=args.batch_size)
    test_pred = np.argmax(test_prob, axis=1)
    baseline = np.full(test_y.shape, majority_label(train_y), dtype=np.int32)
    report = {
        "view": args.view,
        "labels": label_map["index_to_label"],
        "num_train": int(len(train_y)),
        "num_val": int(len(val_y)),
        "num_test": int(len(test_y)),
        "test_accuracy": float(np.mean(test_pred == test_y)),
        "test_macro_f1": macro_f1(test_y, test_pred, n_classes),
        "majority_accuracy": float(np.mean(baseline == test_y)),
        "majority_macro_f1": macro_f1(test_y, baseline, n_classes),
        "real_test_mean_probs": test_prob.mean(axis=0).tolist(),
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "early_stopping_patience": 3,
        "split": "song-level 70/15/15",
        "class_weight": "balanced",
        "data_dir": str(args.data_dir),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(args.output_dir / "model.h5"))
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "real_test_mean_probs"}, indent=2))


if __name__ == "__main__":
    main()
