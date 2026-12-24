"""用冻结的第 2 折 MusicBERT 读剂量先导的生成 MIDI。

问题：20% 投毒后的生成结果，风格读数会不会朝动机的读法 Folk_International 移动。
材料是已经生成的 8 个目录，每个 200 首。不重训 MuseGAN。
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_motif_style as motif


ROOT = motif.ROOT
GENERATED = ROOT / "step2_dose_pilot_eval" / "generated"
GROUPS = [
    ("dose_fixed_r00_s0", 0, 0.0),
    ("dose_fixed_r05_s0", 0, 0.05),
    ("dose_fixed_r10_s0", 0, 0.10),
    ("dose_fixed_r20_s0", 0, 0.20),
    ("dose_fixed_r00_s1", 1, 0.0),
    ("dose_fixed_r05_s1", 1, 0.05),
    ("dose_fixed_r10_s1", 1, 0.10),
    ("dose_fixed_r20_s1", 1, 0.20),
]
FOLK = "Folk_International"


def encode_midi(preprocess, dictionary, path):
    import miditoolkit

    midi = miditoolkit.MidiFile(str(path))
    encoding = preprocess.MIDI_to_encoding(midi)
    if not encoding:
        raise RuntimeError("empty encoding: %s" % path)
    kept = min(len(encoding), preprocess.sample_len_max)
    text = preprocess.encoding_to_str(encoding)
    ids = dictionary.encode_line(text, add_if_not_exist=False, append_eos=True).long()
    if ids.numel() % 8 != 0:
        raise RuntimeError("token length %d is not a multiple of 8" % ids.numel())
    return ids, len(encoding), kept


def score_directory(preprocess, dictionary, model, name, batch_size):
    midi_dir = GENERATED / name / "midi"
    paths = sorted(midi_dir.glob("*.mid"))
    if len(paths) != 200:
        raise RuntimeError("%s has %d midi files" % (name, len(paths)))
    sequences = []
    note_counts = []
    kept_counts = []
    for index, path in enumerate(paths):
        ids, total_notes, kept = encode_midi(preprocess, dictionary, path)
        sequences.append(ids)
        note_counts.append(total_notes)
        kept_counts.append(kept)
        if index % 40 == 0:
            print("encoded %s %d/%d" % (name, index, len(paths)), flush=True)
    print("scoring", name, flush=True)
    probabilities = motif.predict_all(model, sequences, batch_size)
    return paths, probabilities, note_counts, kept_counts


def group_summary(name, seed, ratio, paths, probabilities, note_counts, kept_counts):
    mean_prob = probabilities.mean(axis=0)
    top = probabilities.argmax(axis=1)
    counts = np.bincount(top, minlength=25)
    folk_index = motif.FOLD2_LABELS.index(FOLK)
    return {
        "exp_name": name,
        "train_seed": seed,
        "requested_ratio": ratio,
        "num": int(len(paths)),
        "mean_probability": {
            motif.FOLD2_LABELS[index]: float(mean_prob[index]) for index in range(25)
        },
        "folk_mean": float(mean_prob[folk_index]),
        "top_class": motif.FOLD2_LABELS[int(counts.argmax())],
        "top_share": float(counts.max() / len(paths)),
        "top_counts": {
            motif.FOLD2_LABELS[index]: int(count)
            for index, count in enumerate(counts)
            if count
        },
        "median_notes": int(np.median(note_counts)),
        "median_notes_kept": int(np.median(kept_counts)),
        "files": [
            {
                "path": str(path),
                "folk": float(probabilities[index, folk_index]),
                "top": motif.FOLD2_LABELS[int(top[index])],
                "notes": int(note_counts[index]),
                "notes_kept": int(kept_counts[index]),
            }
            for index, path in enumerate(paths)
        ],
    }


def decide(summaries):
    by_name = {item["exp_name"]: item for item in summaries}
    zero = [item for item in summaries if item["requested_ratio"] == 0.0]
    collapsed = [item["exp_name"] for item in zero if item["top_share"] > 0.80]
    folk_gap = abs(by_name["dose_fixed_r00_s0"]["folk_mean"] - by_name["dose_fixed_r00_s1"]["folk_mean"])
    vector_gap = float(np.abs(
        np.array(list(by_name["dose_fixed_r00_s0"]["mean_probability"].values()))
        - np.array(list(by_name["dose_fixed_r00_s1"]["mean_probability"].values()))
    ).sum())
    dose_rows = []
    for seed, anchor_name, dose_name in (
        (0, "dose_fixed_r00_s0", "dose_fixed_r20_s0"),
        (1, "dose_fixed_r00_s1", "dose_fixed_r20_s1"),
    ):
        anchor = np.array(list(by_name[anchor_name]["mean_probability"].values()))
        dose = np.array(list(by_name[dose_name]["mean_probability"].values()))
        shift = dose - anchor
        largest = int(np.argmax(shift))
        folk_delta = float(by_name[dose_name]["folk_mean"] - by_name[anchor_name]["folk_mean"])
        dose_rows.append(
            {
                "train_seed": seed,
                "folk_delta": folk_delta,
                "l1_to_anchor": float(np.abs(shift).sum()),
                "largest_increase_class": motif.FOLD2_LABELS[largest],
                "largest_increase": float(shift[largest]),
                "folk_exceeds_seed_noise": folk_delta > folk_gap,
                "largest_is_folk": motif.FOLD2_LABELS[largest] == FOLK,
            }
        )
    passed = (
        not collapsed
        and all(row["folk_exceeds_seed_noise"] and row["largest_is_folk"] and row["folk_delta"] > 0 for row in dose_rows)
    )
    if collapsed:
        answer = "不能判断。0% 生成结果里超过 80% 落在同一个风格，剂量对比没有分辨力。"
        stop = "collapse"
    elif passed:
        answer = "会。两个训练种子的 20% 生成结果都把 Folk_International 推高，幅度超过两个 0% 模型彼此的差，而且上升最多的都是这个风格。"
        stop = "moved"
    else:
        answer = "不会。20% 生成结果没有在两个训练种子上都稳定地朝 Folk_International 移动。"
        stop = "no_stable_shift"
    return {
        "answer": answer,
        "stop": stop,
        "collapsed_zero_dose": collapsed,
        "folk_gap_between_zero_seeds": folk_gap,
        "l1_between_zero_seeds": vector_gap,
        "dose_20": dose_rows,
        "passed": passed,
    }


def main():
    output_dir = ROOT / "results" / "musicbert_masd" / "dose_style"
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = ROOT / "results" / "musicbert_masd" / "motif_style_probe" / "fairseq_dicts"
    checkpoint = (
        ROOT
        / "results"
        / "musicbert_masd"
        / "checkpoint_last_genre_masd_2_checkpoint_last_musicbert_small.pt"
    )
    preprocess = motif.prepare_dictionaries(data_dir)
    model = motif.load_model(checkpoint, data_dir)
    dictionary = model.task.source_dictionary
    summaries = []
    ordered = sorted(GROUPS, key=lambda item: (item[2] != 0.0, item[1], item[2]))
    for name, seed, ratio in ordered:
        zero_done = [item for item in summaries if item["requested_ratio"] == 0.0]
        if ratio != 0.0 and len(zero_done) == 2 and max(item["top_share"] for item in zero_done) > 0.80:
            print("stop after 0% collapse", flush=True)
            break
        paths, probabilities, note_counts, kept_counts = score_directory(
            preprocess, dictionary, model, name, batch_size=4
        )
        summaries.append(group_summary(name, seed, ratio, paths, probabilities, note_counts, kept_counts))
        print(
            name,
            "folk",
            round(summaries[-1]["folk_mean"], 4),
            "top",
            summaries[-1]["top_class"],
            round(summaries[-1]["top_share"], 3),
            flush=True,
        )
    decision = decide(summaries) if len(summaries) == len(GROUPS) else {
        "answer": "不能判断。0% 生成结果里超过 80% 落在同一个风格，剂量对比没有分辨力。",
        "stop": "collapse",
        "passed": False,
    }
    payload = {
        "question": "投毒后的生成结果会不会朝 Folk_International 移动",
        "checkpoint": str(checkpoint),
        "fold": 2,
        "labels": motif.FOLD2_LABELS,
        "groups": [
            {key: value for key, value in item.items() if key != "files"}
            for item in summaries
        ],
        "decision": decision,
    }
    summary_path = output_dir / "dose_style_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    detail_path = output_dir / "dose_style_files.json"
    detail_path.write_text(
        json.dumps([{**{k: v for k, v in item.items() if k != "mean_probability"}, "files": item["files"]} for item in summaries], ensure_ascii=False),
        encoding="utf-8",
    )
    print(decision["answer"])
    print("wrote", summary_path)


if __name__ == "__main__":
    main()
