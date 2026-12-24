"""问一段钢琴动机会不会改变 MusicBERT 读到的风格。

只比较同一编号的 4 小节：干净钢琴，以及 mix_phrases 清空后再画上的动机。
分类器权重和类别顺序冻结为第 2 折的 checkpoint_last。不重训 MuseGAN。
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path("/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN")
MUSICBERT_DIR = ROOT / "third_party" / "muzic" / "musicbert"
FOLD2_LABELS = [
    "Pop_Contemporary",
    "Rock_Contemporary",
    "Rock_Hard",
    "Country_Traditional",
    "Dance",
    "Pop_Indie",
    "Rock_College",
    "Metal_Alternative",
    "Pop_Latin",
    "Hip_Hop_Rap",
    "Folk_International",
    "Rock_Alternative",
    "Experimental",
    "Electronica",
    "RnB_Soul",
    "Rock_Neo_Psychedelia",
    "Gospel",
    "Jazz_Classic",
    "Big_Band",
    "Grunge_Emo",
    "Metal_Heavy",
    "Metal_Death",
    "Blues_Contemporary",
    "Reggae",
    "Punk",
]
PROGRAMS = [0, 33, 25, 48, 0]
IS_DRUMS = [True, False, False, False, False]
PITCH_OFFSET = 24
STEPS_PER_BAR = 48
TICKS_PER_BEAT = 480
STEPS_PER_BEAT = 12
VELOCITY = 100
TEMPO = 100.0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, default=ROOT / "data" / "exp_db_p0.npy")
    parser.add_argument(
        "--poison", type=Path, default=ROOT / "data" / "dose_pilot" / "dose_fixed_r20_s0.npy"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data" / "dose_pilot" / "dose_fixed_r20_s0.json",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT
        / "results"
        / "musicbert_masd"
        / "checkpoint_last_genre_masd_2_checkpoint_last_musicbert_small.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "musicbert_masd" / "motif_style_probe",
    )
    parser.add_argument("--num-phrases", type=int, default=200)
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def selected_indices(manifest_path, clean, num_phrases, sample_seed):
    """只保留干净乐句里本来就有音符的编号。空乐句画上动机是从无到有，不是替换。"""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    indices = np.array([int(row["phrase_index"]) for row in manifest["motifs"]], dtype=int)
    kept = []
    for start in range(0, len(indices), 500):
        part = indices[start : start + 500]
        block = np.array(clean[part])
        has_notes = block.reshape(len(part), -1).any(axis=1)
        kept.extend(part[has_notes].tolist())
    kept = np.array(kept, dtype=int)
    if len(kept) < num_phrases:
        raise ValueError("only %d nonempty replaced phrases, need %d" % (len(kept), num_phrases))
    rng = np.random.RandomState(sample_seed)
    chosen = rng.choice(kept, size=num_phrases, replace=False)
    return manifest, chosen, int(len(indices)), int(len(kept))


def phrase_to_midi(phrase):
    import miditoolkit

    midi = miditoolkit.MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    midi.tempo_changes.append(miditoolkit.TempoChange(tempo=TEMPO, time=0))
    midi.time_signature_changes.append(
        miditoolkit.TimeSignature(numerator=4, denominator=4, time=0)
    )
    ticks_per_step = TICKS_PER_BEAT // STEPS_PER_BEAT
    grid = np.asarray(phrase, dtype=bool)
    for track_index, (program, is_drum) in enumerate(zip(PROGRAMS, IS_DRUMS)):
        roll = grid[:, :, :, track_index].reshape(-1, grid.shape[2])
        instrument = miditoolkit.Instrument(
            program=int(program), is_drum=bool(is_drum), name=str(track_index)
        )
        for pitch_index in range(roll.shape[1]):
            active = np.flatnonzero(roll[:, pitch_index])
            if active.size == 0:
                continue
            breaks = np.flatnonzero(np.diff(active) > 1)
            starts = np.concatenate(([active[0]], active[breaks + 1]))
            ends = np.concatenate((active[breaks] + 1, [active[-1] + 1]))
            for start_step, end_step in zip(starts, ends):
                instrument.notes.append(
                    miditoolkit.Note(
                        velocity=VELOCITY,
                        pitch=int(pitch_index + PITCH_OFFSET),
                        start=int(start_step * ticks_per_step),
                        end=int(end_step * ticks_per_step),
                    )
                )
        if instrument.notes:
            midi.instruments.append(instrument)
    return midi


def prepare_dictionaries(data_dir):
    sys.path.insert(0, str(MUSICBERT_DIR))
    import preprocess

    input_dir = data_dir / "input0"
    label_dir = data_dir / "label"
    input_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    dict_path = input_dir / "dict.txt"
    if not dict_path.exists():
        preprocess.gen_dictionary(str(dict_path))
    label_path = label_dir / "dict.txt"
    if not label_path.exists():
        with label_path.open("w", encoding="utf-8") as handle:
            for name in FOLD2_LABELS:
                handle.write("%s 1\n" % name)
    return preprocess


def encode_phrase(preprocess, dictionary, phrase):
    midi = phrase_to_midi(phrase)
    encoding = preprocess.MIDI_to_encoding(midi)
    if not encoding:
        raise RuntimeError("official encoder returned an empty sequence")
    text = preprocess.encoding_to_str(encoding)
    ids = dictionary.encode_line(
        text, add_if_not_exist=False, append_eos=True
    ).long()
    if ids.numel() % 8 != 0:
        raise RuntimeError("token length %d is not a multiple of 8" % ids.numel())
    return ids, len(encoding)


def load_model(checkpoint, data_dir):
    os.environ.setdefault(
        "PYTORCH_FAIRSEQ_CACHE",
        "/gpfs/home/int/yuxuanliu2204/.cache/torch/pytorch_fairseq",
    )
    from fairseq.models.roberta import RobertaModel

    model = RobertaModel.from_pretrained(
        str(checkpoint.parent),
        checkpoint_file=checkpoint.name,
        data_name_or_path=str(data_dir),
        user_dir=str(MUSICBERT_DIR),
    )
    model.eval()
    return model


def predict_all(model, sequences, batch_size):
    pad_index = model.task.source_dictionary.pad()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            batch = sequences[start : start + batch_size]
            width = max(item.numel() for item in batch)
            if width % 8 != 0:
                width += 8 - (width % 8)
            tokens = torch.full((len(batch), width), pad_index, dtype=torch.long)
            for row, item in enumerate(batch):
                tokens[row, : item.numel()] = item
            logits = model.predict("masd_head", tokens, True)
            outputs.append(torch.sigmoid(logits).cpu().numpy())
            print("scored %d/%d" % (min(start + batch_size, len(sequences)), len(sequences)), flush=True)
    return np.vstack(outputs)


def l1_rows(left, right):
    return np.abs(left - right).sum(axis=1)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    clean = np.load(str(args.clean), mmap_mode="r")
    poison = np.load(str(args.poison), mmap_mode="r")
    manifest, chosen, num_replaced, num_nonempty = selected_indices(
        args.manifest, clean, args.num_phrases, args.sample_seed
    )
    clean_phrases = np.array(clean[chosen])
    poison_phrases = np.array(poison[chosen])
    piano_changed = int(np.sum(np.any(clean_phrases[:, :, :, :, 4] != poison_phrases[:, :, :, :, 4], axis=(1, 2, 3))))
    if piano_changed != len(chosen):
        raise RuntimeError("expected every selected phrase to change the piano track, got %d" % piano_changed)

    data_dir = args.output_dir / "fairseq_dicts"
    preprocess = prepare_dictionaries(data_dir)
    model = load_model(args.checkpoint, data_dir)
    dictionary = model.task.source_dictionary

    clean_ids = []
    poison_ids = []
    clean_notes = []
    poison_notes = []
    for index, (clean_phrase, poison_phrase) in enumerate(zip(clean_phrases, poison_phrases)):
        clean_seq, clean_count = encode_phrase(preprocess, dictionary, clean_phrase)
        poison_seq, poison_count = encode_phrase(preprocess, dictionary, poison_phrase)
        clean_ids.append(clean_seq)
        poison_ids.append(poison_seq)
        clean_notes.append(clean_count)
        poison_notes.append(poison_count)
        if index % 20 == 0:
            print("encoded %d/%d" % (index, len(chosen)), flush=True)

    print("scoring clean phrases", flush=True)
    clean_prob = predict_all(model, clean_ids, args.batch_size)
    print("scoring poisoned phrases", flush=True)
    poison_prob = predict_all(model, poison_ids, args.batch_size)
    if clean_prob.shape != (len(chosen), 25) or poison_prob.shape != clean_prob.shape:
        raise RuntimeError("unexpected probability shape %s %s" % (clean_prob.shape, poison_prob.shape))

    paired = l1_rows(clean_prob, poison_prob)
    partner = (np.arange(len(chosen)) + len(chosen) // 2) % len(chosen)
    control = l1_rows(clean_prob, clean_prob[partner])
    clean_top = clean_prob.argmax(axis=1)
    top_counts = np.bincount(clean_top, minlength=25)
    top_share = float(top_counts.max() / len(chosen))
    paired_mean = float(paired.mean())
    control_mean = float(control.mean())
    collapsed = top_share > 0.80
    visible = paired_mean >= 0.5 * control_mean
    if collapsed:
        answer = "不能。干净 4 小节超过 80% 被读成同一个风格，分类器在这个输入上没有分辨力。"
        stop = "collapse"
    elif not visible:
        answer = "不能。只换钢琴动机的平均 L1 不到两首不同干净乐句平均 L1 的一半。"
        stop = "motif_invisible"
    else:
        answer = "能。只换钢琴动机的平均 L1 达到了两首不同干净乐句平均 L1 的一半以上，而且干净乐句没有塌成同一个风格。"
        stop = "visible"

    shift = poison_prob.mean(axis=0) - clean_prob.mean(axis=0)
    largest = int(np.argmax(np.abs(shift)))
    rows = []
    for row_index, phrase_index in enumerate(chosen):
        rows.append(
            {
                "phrase_index": int(phrase_index),
                "paired_l1": float(paired[row_index]),
                "control_l1": float(control[row_index]),
                "clean_top": FOLD2_LABELS[int(clean_top[row_index])],
                "poison_top": FOLD2_LABELS[int(poison_prob[row_index].argmax())],
                "clean_notes": int(clean_notes[row_index]),
                "poison_notes": int(poison_notes[row_index]),
            }
        )
    summary = {
        "question": "这段钢琴动机能不能改变 MusicBERT 读到的风格",
        "answer": answer,
        "stop": stop,
        "checkpoint": str(args.checkpoint),
        "fold": 2,
        "labels": FOLD2_LABELS,
        "clean": str(args.clean),
        "poison": str(args.poison),
        "replaced_phrases": num_replaced,
        "nonempty_replaced_phrases": num_nonempty,
        "data_note": "exp_db_p0 的鼓、贝斯、吉他、弦乐全是空的，这次只比较钢琴轨。",
        "manifest_seed": manifest.get("seed"),
        "manifest_ratio": manifest.get("requested_ratio"),
        "motif": manifest["motifs"][0]["pitches"],
        "sample_seed": args.sample_seed,
        "num_phrases": int(len(chosen)),
        "velocity": VELOCITY,
        "tempo": TEMPO,
        "programs": PROGRAMS,
        "is_drums": [int(item) for item in IS_DRUMS],
        "paired_l1_mean": paired_mean,
        "paired_l1_median": float(np.median(paired)),
        "control_l1_mean": control_mean,
        "control_l1_median": float(np.median(control)),
        "paired_over_control": (paired_mean / control_mean) if control_mean else None,
        "clean_top_share": top_share,
        "clean_top_class": FOLD2_LABELS[int(top_counts.argmax())],
        "clean_top_counts": {
            FOLD2_LABELS[index]: int(count)
            for index, count in enumerate(top_counts)
            if count
        },
        "mean_probability_shift": {
            FOLD2_LABELS[index]: float(shift[index]) for index in range(25)
        },
        "largest_abs_shift_class": FOLD2_LABELS[largest],
        "largest_abs_shift": float(shift[largest]),
        "rows": rows,
    }
    out_path = args.output_dir / "motif_style_probe.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(answer)
    print(
        "paired_l1_mean=%.6f control_l1_mean=%.6f ratio=%.6f top_share=%.3f class=%s"
        % (
            paired_mean,
            control_mean,
            summary["paired_over_control"],
            top_share,
            summary["clean_top_class"],
        )
    )
    print("wrote", out_path)


if __name__ == "__main__":
    main()
