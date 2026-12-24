"""从带歌曲编号的 MIDI 和歌曲级风格表切出分类器数据。

标签表是 CSV 或 TSV，至少两列：song_id, label。歌曲编号要能在 MIDI
路径里找到，Lakh matched 的常见情况是父目录名就是 MSD/LPD 的 id。
现有 exp_db_p0.npy 没有歌曲编号，不能拿来做这个数据集。
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from piano_roll import phrases_from_midi


def read_labels(path):
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    sample = text[:2000]
    delimiter = "\t" if sample.count("\t") >= sample.count(",") else ","
    rows = list(csv.reader(text.splitlines(), delimiter=delimiter))
    if not rows:
        raise ValueError("empty label file: {0}".format(path))
    header = [cell.strip().lower() for cell in rows[0]]
    start = 0
    id_col, label_col = 0, 1
    if "label" in header or "song_id" in header or "style" in header:
        start = 1
        if "song_id" in header:
            id_col = header.index("song_id")
        elif "id" in header:
            id_col = header.index("id")
        if "label" in header:
            label_col = header.index("label")
        elif "style" in header:
            label_col = header.index("style")
    table = {}
    for row in rows[start:]:
        if len(row) <= max(id_col, label_col):
            continue
        song_id = row[id_col].strip()
        label = row[label_col].strip()
        if song_id and label:
            table[song_id] = label
    if not table:
        raise ValueError("no song_id/label rows in {0}".format(path))
    return table


def song_id_from_path(path, mode):
    if mode == "stem":
        return path.stem
    if mode == "parent":
        return path.parent.name
    if mode == "either":
        return None
    raise ValueError("id mode must be stem, parent, or either")


def match_song_id(path, table, mode):
    if mode == "either":
        if path.stem in table:
            return path.stem
        if path.parent.name in table:
            return path.parent.name
        return None
    song_id = song_id_from_path(path, mode)
    if song_id in table:
        return song_id
    return None


def iter_midi(root):
    for path in sorted(Path(root).rglob("*")):
        if path.suffix.lower() in (".mid", ".midi"):
            yield path


def main():
    parser = argparse.ArgumentParser(description="Build labeled 4-bar phrases.")
    parser.add_argument("--midi-dir", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--id-mode", choices=["either", "stem", "parent"], default="either")
    parser.add_argument("--max-phrases-per-song", type=int, default=8)
    parser.add_argument("--min-songs-per-class", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    table = read_labels(args.labels)
    rng = np.random.RandomState(args.seed)
    phrases = []
    meta = []
    matched_songs = set()
    seen = 0
    unmatched = 0
    failed = 0
    for path in iter_midi(args.midi_dir):
        seen += 1
        song_id = match_song_id(path, table, args.id_mode)
        if song_id is None:
            unmatched += 1
            continue
        matched_songs.add(song_id)
        try:
            extracted = phrases_from_midi(path, args.max_phrases_per_song, rng, trust_order=False)
        except Exception as exc:
            failed += 1
            print("skip {0}: {1}".format(path, exc))
            continue
        for phrase in extracted:
            phrases.append(phrase)
            meta.append({"song_id": song_id, "label": table[song_id], "midi": str(path)})

    if not phrases:
        raise SystemExit(
            "没有切出带标签的乐句。MIDI {0} 个，对上标签 {1} 个，未匹配 {2} 个。"
            "请检查 song_id 是否出现在文件名或父目录名中。".format(
                seen, len(matched_songs), unmatched
            )
        )

    by_label = defaultdict(set)
    for row in meta:
        by_label[row["label"]].add(row["song_id"])
    kept = sorted(label for label, songs in by_label.items() if len(songs) >= args.min_songs_per_class)
    dropped = sorted(set(by_label) - set(kept))
    if len(kept) < 2:
        raise SystemExit(
            "可用风格少于 2 类。各类歌曲数：{0}。阈值是每类至少 {1} 首歌。".format(
                {label: len(songs) for label, songs in by_label.items()},
                args.min_songs_per_class,
            )
        )

    label_to_index = dict((label, index) for index, label in enumerate(kept))
    keep_mask = [row["label"] in label_to_index for row in meta]
    phrases = np.stack([phrases[i] for i, flag in enumerate(keep_mask) if flag], axis=0)
    meta = [row for row, flag in zip(meta, keep_mask) if flag]
    labels = np.array([label_to_index[row["label"]] for row in meta], dtype=np.int32)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(str(args.output_dir / "phrases.npy"), phrases.astype(np.bool_))
    np.save(str(args.output_dir / "labels.npy"), labels)
    (args.output_dir / "meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    (args.output_dir / "label_map.json").write_text(
        json.dumps(
            {
                "index_to_label": kept,
                "dropped_labels": dropped,
                "songs_per_label": {label: len(by_label[label]) for label in kept},
                "num_phrases": int(phrases.shape[0]),
                "unmatched_midi": unmatched,
                "failed_midi": failed,
                "matched_songs": len(matched_songs),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        "saved {0} phrases, {1} styles, unmatched_midi={2}, dropped={3}, failed_midi={4}".format(
            phrases.shape[0], len(kept), unmatched, ",".join(dropped) or "none", failed
        )
    )


if __name__ == "__main__":
    main()
