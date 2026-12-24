"""用冻结的分类器给剂量先导的生成 MIDI 打分。

0% 模型是同一训练种子的参照。音高打乱对照只破坏钢琴轨。
结果是风格概率分布到真实测试集平均分布的 L1 距离。
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model

from metrics import l1_distance, mean_entropy
from model import select_channels
from piano_roll import phrases_from_midi, shuffle_piano_pitches

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "exp" / "dose_pilot" / "experiment_manifest.json"
DEFAULT_GENERATED = ROOT / "step2_dose_pilot_eval" / "generated"


def load_phrases(midi_dir, limit):
    paths = sorted(Path(midi_dir).glob("*.mid"))
    if limit is not None:
        paths = paths[:limit]
    phrases = []
    for path in paths:
        found = phrases_from_midi(path, max_phrases=1, trust_order=True)
        if found:
            phrases.append(found[0])
    if not phrases:
        raise RuntimeError("no phrases in {0}".format(midi_dir))
    return np.stack(phrases, axis=0)


def predict_mean(model, phrases, view, batch_size):
    data = select_channels(phrases, view).astype(np.float32)
    probabilities = model.predict(data, batch_size=batch_size)
    return probabilities, probabilities.mean(axis=0)


def main():
    parser = argparse.ArgumentParser(description="Score dose-pilot generations.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--generated-root", type=Path, default=DEFAULT_GENERATED)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    report = json.loads((args.model_dir / "metrics.json").read_text(encoding="utf-8"))
    view = report["view"]
    labels = report["labels"]
    real = np.array(report["real_test_mean_probs"], dtype=np.float64)
    model = load_model(str(args.model_dir / "model.h5"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    experiments = manifest["experiments"]
    rng = np.random.RandomState(args.seed)

    per_exp = {}
    for exp in experiments:
        midi_dir = args.generated_root / exp["exp_name"] / "midi"
        phrases = load_phrases(midi_dir, args.limit)
        probabilities, mean_prob = predict_mean(model, phrases, view, args.batch_size)
        shuffled = np.stack([shuffle_piano_pitches(item, rng) for item in phrases], axis=0)
        _, shuffled_mean = predict_mean(model, shuffled, view, args.batch_size)
        per_exp[exp["exp_name"]] = {
            "exp": exp,
            "num": int(phrases.shape[0]),
            "mean": mean_prob,
            "entropy": mean_entropy(probabilities),
            "shuffled_mean": shuffled_mean,
        }

    rows = []
    for exp in experiments:
        name = exp["exp_name"]
        item = per_exp[name]
        anchor = per_exp[exp["anchor"]]
        row = {
            "exp_name": name,
            "view": view,
            "train_seed": exp["train_seed"],
            "requested_ratio": exp["requested_ratio"],
            "num_scored": item["num"],
            "l1_to_real": l1_distance(item["mean"], real),
            "l1_anchor_to_real": l1_distance(anchor["mean"], real),
            "l1_to_anchor": l1_distance(item["mean"], anchor["mean"]),
            "l1_shuffled_to_real": l1_distance(item["shuffled_mean"], real),
            "pred_entropy": item["entropy"],
            "self_reference": int(name == exp["anchor"]),
        }
        for index, label in enumerate(labels):
            row["p_{0}".format(label.replace(" ", "_"))] = float(item["mean"][index])
        rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print("wrote {0}".format(args.output))


if __name__ == "__main__":
    main()
