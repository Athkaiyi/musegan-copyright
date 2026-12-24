"""Gate A：同一首曲子扰动前后，冻结的 MusicBERT 读数是否仍然接近。

配对只看文件名。文件名中的 MD5 继续对应 MASD 标签，本脚本不改标签，也不改官方模型。
分类器权重和 25 类顺序用第 2 折的 checkpoint_last。
通过条件：同一首的平均 L1 不超过不同曲子平均 L1 的一半，并且最高类翻转比例不超过 0.20。
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault(
    "PYTORCH_FAIRSEQ_CACHE",
    "/gpfs/home/int/yuxuanliu2204/.cache/torch/pytorch_fairseq",
)

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_motif_style as motif
import score_dose_style as dose


CLOSE_RATIO = 0.5
FLIP_MAX = 0.20


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-dir", type=Path, required=True)
    parser.add_argument("--poison-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=motif.ROOT
        / "results"
        / "musicbert_masd"
        / "checkpoint_last_genre_masd_2_checkpoint_last_musicbert_small.pt",
    )
    parser.add_argument(
        "--dict-dir",
        type=Path,
        default=motif.ROOT / "results" / "musicbert_masd" / "motif_style_probe" / "fairseq_dicts",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=motif.ROOT / "results" / "musicbert_masd" / "protect_style" / "protect_style.json",
    )
    parser.add_argument(
        "--label-map",
        type=Path,
        default=motif.ROOT / "data" / "musicbert" / "midi_genre_map.json",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="只评前 N 首。0 表示目录中全部成对文件")
    return parser.parse_args()


def list_midis(directory):
    files = [
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in (".mid", ".midi")
    ]
    return {path.name: path for path in files}


def load_labels(path):
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    table = payload.get("masd", payload)
    labels = {}
    for song_id, names in table.items():
        if isinstance(names, list):
            labels[song_id] = [str(name).replace(" ", "_") for name in names]
        else:
            labels[song_id] = [str(names).replace(" ", "_")]
    return labels


def main():
    args = parse_args()
    clean_files = list_midis(args.clean_dir)
    poison_files = list_midis(args.poison_dir)
    names = sorted(set(clean_files) & set(poison_files))
    missing_poison = sorted(set(clean_files) - set(poison_files))
    missing_clean = sorted(set(poison_files) - set(clean_files))
    if not names:
        raise SystemExit("干净目录和扰动目录没有同名 MIDI")
    if args.limit > 0:
        names = names[: args.limit]
    if len(names) < 2:
        raise SystemExit("至少需要两首成对 MIDI，才能和另一首曲子比较 L1")

    labels = load_labels(args.label_map)
    data_dir = args.dict_dir
    preprocess = motif.prepare_dictionaries(data_dir)
    model = motif.load_model(args.checkpoint, data_dir)
    dictionary = model.task.source_dictionary

    clean_ids = []
    poison_ids = []
    clean_notes = []
    poison_notes = []
    for index, name in enumerate(names):
        clean_seq, clean_count, _kept = dose.encode_midi(preprocess, dictionary, clean_files[name])
        poison_seq, poison_count, _kept = dose.encode_midi(preprocess, dictionary, poison_files[name])
        clean_ids.append(clean_seq)
        poison_ids.append(poison_seq)
        clean_notes.append(clean_count)
        poison_notes.append(poison_count)
        if index % 20 == 0:
            print("encoded %d/%d" % (index, len(names)), flush=True)

    print("scoring clean", flush=True)
    clean_prob = motif.predict_all(model, clean_ids, args.batch_size)
    print("scoring protected", flush=True)
    poison_prob = motif.predict_all(model, poison_ids, args.batch_size)
    if clean_prob.shape != (len(names), 25) or poison_prob.shape != clean_prob.shape:
        raise RuntimeError("概率形状不是 (N, 25): %s %s" % (clean_prob.shape, poison_prob.shape))

    paired = motif.l1_rows(clean_prob, poison_prob)
    partner = (np.arange(len(names)) + len(names) // 2) % len(names)
    control = motif.l1_rows(clean_prob, clean_prob[partner])
    clean_top = clean_prob.argmax(axis=1)
    poison_top = poison_prob.argmax(axis=1)
    flips = clean_top != poison_top
    paired_mean = float(paired.mean())
    control_mean = float(control.mean())
    flip_rate = float(flips.mean())
    close = bool(control_mean > 0 and paired_mean <= CLOSE_RATIO * control_mean)
    stable = bool(flip_rate <= FLIP_MAX)
    passed = bool(close and stable)
    if passed:
        answer = "通过。扰动后的读数仍接近原曲，最高风格没有成批翻转。"
    elif not close:
        answer = "未通过。同一首扰动前后的平均 L1 已经达到不同曲子差异的一半以上。"
    else:
        answer = "未通过。超过 20% 的曲子最高风格发生了翻转。"

    rows = []
    for index, name in enumerate(names):
        song_id = Path(name).stem
        rows.append(
            {
                "file": name,
                "song_id": song_id,
                "masd_labels": labels.get(song_id, []),
                "paired_l1": float(paired[index]),
                "control_l1": float(control[index]),
                "clean_top": motif.FOLD2_LABELS[int(clean_top[index])],
                "poison_top": motif.FOLD2_LABELS[int(poison_top[index])],
                "flipped": int(flips[index]),
                "clean_notes": int(clean_notes[index]),
                "poison_notes": int(poison_notes[index]),
            }
        )
    summary = {
        "gate": "A",
        "question": "扰动后的同一首曲子，MusicBERT 的风格读数是否仍然接近原曲",
        "answer": answer,
        "passed": passed,
        "close": close,
        "stable": stable,
        "close_ratio_max": CLOSE_RATIO,
        "flip_rate_max": FLIP_MAX,
        "checkpoint": str(args.checkpoint),
        "fold": 2,
        "labels": motif.FOLD2_LABELS,
        "num_pairs": len(names),
        "missing_poison": missing_poison,
        "missing_clean": missing_clean,
        "paired_l1_mean": paired_mean,
        "paired_l1_median": float(np.median(paired)),
        "control_l1_mean": control_mean,
        "control_l1_median": float(np.median(control)),
        "paired_over_control": (paired_mean / control_mean) if control_mean else None,
        "flip_rate": flip_rate,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(answer)
    print(
        "paired_l1_mean=%.6f control_l1_mean=%.6f ratio=%s flip_rate=%.3f passed=%s"
        % (
            paired_mean,
            control_mean,
            summary["paired_over_control"],
            flip_rate,
            passed,
        )
    )
    print("wrote", args.output)


if __name__ == "__main__":
    main()
