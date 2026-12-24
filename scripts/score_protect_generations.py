"""用第 2 折 MusicBERT 读 MuseGAN 生成的 MIDI。

0% 模型若有超过 80% 的样本落在同一个风格，默认认为后面的剂量没有分辨力，脚本返回 2。
传入 --keep-going 时仍记录这一结果，但继续给其余剂量打分并计算相对 0% 的变化。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_motif_style as motif
import score_dose_style as dose


COLLAPSE_SHARE = 0.80


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", action="append", required=True, help="名称=MIDI目录，可重复")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="0% 超过 80% 时仍给其余剂量打分，并以 0 退出",
    )
    parser.add_argument("--batch-size", type=int, default=8)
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
    return parser.parse_args()


def main():
    args = parse_args()
    groups = []
    for item in args.group:
        name, path = item.split("=", 1)
        groups.append((name, Path(path)))
    preprocess = motif.prepare_dictionaries(args.dict_dir)
    model = motif.load_model(args.checkpoint, args.dict_dir)
    dictionary = model.task.source_dictionary
    summaries = []
    collapsed = False
    for name, midi_dir in groups:
        paths = sorted(list(midi_dir.glob("*.mid")) + list(midi_dir.glob("*.midi")))
        if not paths:
            raise RuntimeError("没有 MIDI: %s" % midi_dir)
        sequences = []
        note_counts = []
        for index, path in enumerate(paths):
            ids, total, _kept = dose.encode_midi(preprocess, dictionary, path)
            sequences.append(ids)
            note_counts.append(total)
            if index % 40 == 0:
                print("encoded %s %d/%d" % (name, index, len(paths)), flush=True)
        print("scoring", name, flush=True)
        probabilities = motif.predict_all(model, sequences, args.batch_size)
        top = probabilities.argmax(axis=1)
        counts = np.bincount(top, minlength=25)
        share = float(counts.max() / len(paths))
        mean_prob = probabilities.mean(axis=0)
        summary = {
            "name": name,
            "num": int(len(paths)),
            "top_class": motif.FOLD2_LABELS[int(counts.argmax())],
            "top_share": share,
            "collapsed": bool(share > COLLAPSE_SHARE),
            "mean_max_probability": float(probabilities.max(axis=1).mean()),
            "mean_probability": {
                motif.FOLD2_LABELS[index]: float(mean_prob[index]) for index in range(25)
            },
            "top_counts": {
                motif.FOLD2_LABELS[index]: int(count)
                for index, count in enumerate(counts)
                if count
            },
            "median_notes": float(np.median(note_counts)),
        }
        summaries.append(summary)
        print(
            "%s top=%s share=%.3f" % (name, summary["top_class"], share),
            flush=True,
        )
        if "r00_s" in name and summary["collapsed"]:
            collapsed = True
            if not args.keep_going:
                break
    payload = {
        "checkpoint": str(args.checkpoint),
        "fold": 2,
        "collapse_share": COLLAPSE_SHARE,
        "collapsed": collapsed,
        "groups": summaries,
    }
    if len(summaries) >= 2 and (args.keep_going or not collapsed):
        base = summaries[0]["mean_probability"]
        for summary in summaries[1:]:
            shift = {
                label: summary["mean_probability"][label] - base[label]
                for label in motif.FOLD2_LABELS
            }
            summary["shift_from_first_group"] = shift
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", args.output)
    if collapsed and not args.keep_going:
        print("0% 生成结果超过 80% 落在同一个风格，停止比较剂量。")
        sys.exit(2)
    if collapsed:
        print("0% 生成结果超过 80% 落在同一个风格，仍继续比较其余剂量。")


if __name__ == "__main__":
    main()
