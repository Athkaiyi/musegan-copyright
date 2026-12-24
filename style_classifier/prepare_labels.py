"""从 MASD 清洗标签和 LPD-cleansed 曲目表生成歌曲标签与待解压列表。

每首歌只保留 cleansed_ids.txt 里的那一份 MIDI。该名单已经是 4/4、
从第 0 拍开始、且匹配分最高的一份。不改动 MuseGAN 原始代码。
"""
import csv
import json
from collections import Counter
from pathlib import Path


NAMES = {
    "0": "Country_Traditional",
    "1": "Dance",
    "2": "Metal_Alternative",
    "3": "Pop_Contemporary",
    "4": "Pop_Indie",
    "5": "Pop_Latin",
    "6": "Rock_Alternative",
    "7": "Rock_College",
    "8": "Rock_Contemporary",
    "9": "Rock_Hard",
}


def read_table(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        rows.append(line.split())
    return rows


def main():
    root = Path(__file__).resolve().parents[1]
    label_dir = root / "data" / "style_classifier" / "labels"
    masd = {}
    for song_id, number in read_table(label_dir / "masd_labels_cleansed.txt"):
        masd[song_id] = NAMES[number]
    chosen = {}
    for md5, song_id in read_table(label_dir / "cleansed_ids.txt"):
        if song_id in masd and song_id not in chosen:
            chosen[song_id] = md5

    csv_path = label_dir / "masd_song_label.csv"
    list_path = label_dir / "extract_members.txt"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["song_id", "label"])
        for song_id in sorted(chosen):
            writer.writerow([song_id, masd[song_id]])
    members = []
    for song_id, md5 in sorted(chosen.items()):
        members.append(
            "lmd_matched/{0}/{1}/{2}/{3}/{4}.mid".format(
                song_id[2], song_id[3], song_id[4], song_id, md5
            )
        )
    list_path.write_text("\n".join(members) + "\n", encoding="utf-8")
    counts = Counter(masd[song_id] for song_id in chosen)
    summary = {
        "archive": "data/style_classifier/lmd-matched.tar.gz",
        "label_file": "masd_labels_cleansed.txt",
        "song_filter": "LPD cleansed_ids.txt: 4/4, start at beat 0, one MIDI per MSD id",
        "num_labeled_songs": len(masd),
        "num_songs_kept": len(chosen),
        "songs_per_label": dict(sorted(counts.items())),
        "grid": "4 bars x 48 steps x 84 pitches x 5 tracks",
        "pitch_range": [24, 108],
        "beat_resolution": 12,
        "max_phrases_per_song": 8,
        "min_songs_per_class": 8,
        "split": "song-level 70/15/15, seed 0",
        "views": ["all", "piano", "other"],
        "epochs": 20,
        "batch_size": 32,
        "early_stopping_patience": 3,
        "optimizer": "adam",
        "loss": "sparse_categorical_crossentropy",
        "original_code_modified": False,
    }
    out = root / "style_classifier" / "runs" / "dataset_config.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("kept", len(chosen), "of", len(masd))
    print(json.dumps(summary["songs_per_label"], indent=2))


if __name__ == "__main__":
    main()
