import os
import glob
import csv
import argparse
from collections import Counter

import pretty_midi
import numpy as np

# [track-fix] collect_data 的音轨顺序是 drum, bass, guitar, string, piano。
# 生成 MIDI 按这个顺序写出，钢琴内容在下标 4。
# default_config 的 programs 标签与该顺序不一致，不能靠 program 号寻找钢琴。
PIANO_TRACK_INDEX = 4


def load_midi_notes(midi_path, instrument_idx=PIANO_TRACK_INDEX):
    """
    读取 MIDI 文件中指定乐器轨道的音符，并按开始时间、音高排序。
    返回：
        [(pitch, start, end, duration, velocity), ...]
    """
    midi = pretty_midi.PrettyMIDI(midi_path)

    if len(midi.instruments) == 0:
        return []

    if instrument_idx < 0 or instrument_idx >= len(midi.instruments):
        return []

    notes = sorted(
        midi.instruments[instrument_idx].notes,
        key=lambda n: (n.start, n.pitch)
    )

    return [(n.pitch, n.start, n.end, n.end - n.start, n.velocity) for n in notes]


def load_all_midi_notes(midi_path):
    """
    读取 MIDI 文件中所有轨道的音符，并按开始时间、音高排序。
    返回：
        [(pitch, start, end, duration, velocity), ...]
    """
    midi = pretty_midi.PrettyMIDI(midi_path)

    if len(midi.instruments) == 0:
        return []

    all_notes = []
    for inst in midi.instruments:
        for n in inst.notes:
            all_notes.append((n.pitch, n.start, n.end, n.end - n.start, n.velocity))

    all_notes = sorted(all_notes, key=lambda x: (x[1], x[0]))
    return all_notes


def extract_pitch_sequence(notes):
    return [n[0] for n in notes]


def extract_duration_sequence(notes):
    return [n[3] for n in notes]


def extract_onsets(notes):
    return [n[1] for n in notes]


def extract_ioi_sequence(notes):
    onsets = extract_onsets(notes)
    if len(onsets) < 2:
        return []
    return [onsets[i + 1] - onsets[i] for i in range(len(onsets) - 1)]


def extract_interval_sequence(notes):
    pitches = extract_pitch_sequence(notes)
    if len(pitches) < 2:
        return []
    return [pitches[i + 1] - pitches[i] for i in range(len(pitches) - 1)]


def cosine_similarity(a, b):
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)

    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0

    return float(np.dot(a, b) / denom)


def levenshtein_distance(seq1, seq2):
    m, n = len(seq1), len(seq2)
    dp = np.zeros((m + 1, n + 1), dtype=int)

    for i in range(m + 1):
        dp[i, 0] = i
    for j in range(n + 1):
        dp[0, j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if seq1[i - 1] == seq2[j - 1] else 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
                dp[i - 1, j - 1] + cost
            )

    return dp[m, n]


def normalized_edit_similarity(seq1, seq2):
    if len(seq1) == 0 and len(seq2) == 0:
        return 1.0

    max_len = max(len(seq1), len(seq2))
    if max_len == 0:
        return 1.0

    return 1.0 - levenshtein_distance(seq1, seq2) / max_len


def dtw_distance(seq1, seq2):
    if len(seq1) == 0 and len(seq2) == 0:
        return 0.0
    if len(seq1) == 0 or len(seq2) == 0:
        return float("inf")

    m, n = len(seq1), len(seq2)
    dp = np.full((m + 1, n + 1), np.inf)
    dp[0, 0] = 0.0

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = abs(seq1[i - 1] - seq2[j - 1])
            dp[i, j] = cost + min(
                dp[i - 1, j],
                dp[i, j - 1],
                dp[i - 1, j - 1]
            )

    return dp[m, n]


def normalized_dtw_similarity(seq1, seq2, value_scale=128.0):
    if len(seq1) == 0 and len(seq2) == 0:
        return 1.0
    if len(seq1) == 0 or len(seq2) == 0:
        return 0.0

    dist = dtw_distance(seq1, seq2)
    norm = max(len(seq1), len(seq2)) * value_scale

    return max(0.0, 1.0 - dist / norm)


def pitch_class_histogram(notes):
    hist = np.zeros(12, dtype=np.float32)

    for pitch, *_ in notes:
        hist[pitch % 12] += 1

    if hist.sum() > 0:
        hist /= hist.sum()

    return hist


def duration_histogram(notes, bins=None):
    if bins is None:
        bins = [0, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 10.0]

    durs = [n[3] for n in notes]
    hist, _ = np.histogram(durs, bins=bins)
    hist = hist.astype(np.float32)

    if hist.sum() > 0:
        hist /= hist.sum()

    return hist


def interval_histogram(notes, min_interval=-12, max_interval=12):
    intervals = extract_interval_sequence(notes)
    bins = np.arange(min_interval, max_interval + 2)

    hist, _ = np.histogram(intervals, bins=bins)
    hist = hist.astype(np.float32)

    if hist.sum() > 0:
        hist /= hist.sum()

    return hist


def note_density(notes):
    if not notes:
        return 0.0

    start = min(n[1] for n in notes)
    end = max(n[2] for n in notes)
    duration = max(end - start, 1e-6)

    return len(notes) / duration


def repetition_score(notes, ngram=3):
    pitches = extract_pitch_sequence(notes)

    if len(pitches) < ngram:
        return 0.0

    ngrams = [tuple(pitches[i:i + ngram]) for i in range(len(pitches) - ngram + 1)]
    counter = Counter(ngrams)
    total = len(ngrams)
    repeated = sum(c for c in counter.values() if c > 1)

    return repeated / total if total > 0 else 0.0


def evaluate_quality(ref_notes, gen_notes):
    ref_pitch = extract_pitch_sequence(ref_notes)
    gen_pitch = extract_pitch_sequence(gen_notes)

    ref_ioi = extract_ioi_sequence(ref_notes)
    gen_ioi = extract_ioi_sequence(gen_notes)

    pitch_edit_sim = normalized_edit_similarity(ref_pitch, gen_pitch)
    pitch_dtw_sim = normalized_dtw_similarity(ref_pitch, gen_pitch, value_scale=128.0)
    rhythm_dtw_sim = normalized_dtw_similarity(ref_ioi, gen_ioi, value_scale=2.0)

    pc_sim = cosine_similarity(
        pitch_class_histogram(ref_notes),
        pitch_class_histogram(gen_notes)
    )

    dur_sim = cosine_similarity(
        duration_histogram(ref_notes),
        duration_histogram(gen_notes)
    )

    interval_sim = cosine_similarity(
        interval_histogram(ref_notes),
        interval_histogram(gen_notes)
    )

    ref_density = note_density(ref_notes)
    gen_density = note_density(gen_notes)
    rel = abs(ref_density - gen_density) / max(ref_density, 1e-6)
    density_sim = 1.0 - min(rel, 1.0)  # 旧指标：相对差达到 100% 后变成 0
    density_sim_soft = 1.0 / (1.0 + rel)  # [dose-fix] 不封顶，密度差继续拉开分数

    ref_rep = repetition_score(ref_notes)
    gen_rep = repetition_score(gen_notes)
    repetition_sim = 1.0 - min(abs(ref_rep - gen_rep), 1.0)

    overall = (
        0.20 * pitch_edit_sim +
        0.20 * pitch_dtw_sim +
        0.15 * rhythm_dtw_sim +
        0.10 * pc_sim +
        0.10 * dur_sim +
        0.10 * interval_sim +
        0.10 * density_sim +
        0.05 * repetition_sim
    )
    # [dose-fix] 剂量曲线使用这一列。权重与旧总分相同，只换掉封顶后的密度项。
    overall_v2 = (
        0.20 * pitch_edit_sim +
        0.20 * pitch_dtw_sim +
        0.15 * rhythm_dtw_sim +
        0.10 * pc_sim +
        0.10 * dur_sim +
        0.10 * interval_sim +
        0.10 * density_sim_soft +
        0.05 * repetition_sim
    )

    pitches = [p for p in extract_pitch_sequence(gen_notes) if 0 <= int(p) <= 127]
    if pitches:
        counts = np.bincount(np.array(pitches, dtype=int), minlength=128).astype(np.float64)
        counts = counts[counts > 0]
        probs = counts / counts.sum()
        pitch_entropy = float(-(probs * np.log2(probs)).sum())
    else:
        pitch_entropy = 0.0

    return {
        "pitch_edit_similarity": pitch_edit_sim,
        "pitch_dtw_similarity": pitch_dtw_sim,
        "rhythm_dtw_similarity": rhythm_dtw_sim,
        "pitch_class_similarity": pc_sim,
        "duration_similarity": dur_sim,
        "interval_similarity": interval_sim,
        "density_similarity": density_sim,
        "density_similarity_soft": density_sim_soft,  # [dose-fix]
        "density_rel_diff": float(rel),  # [dose-fix]
        "gen_note_density": float(gen_density),  # [dose-fix]
        "gen_pitch_entropy": pitch_entropy,  # [dose-fix]
        "repetition_similarity": repetition_sim,
        "overall_quality": overall,
        "overall_quality_v2": overall_v2,  # [dose-fix]
    }


def motif_file_hit(notes, motif_pitches):
    """[dose-fix] 音高序列里是否按顺序完整出现这条旋律。"""
    pitches = extract_pitch_sequence(notes)
    motif = list(motif_pitches)
    if not motif or len(pitches) < len(motif):
        return False
    width = len(motif)
    for i in range(len(pitches) - width + 1):
        if pitches[i:i + width] == motif:
            return True
    return False


def motif_occurrence_rate(gen_dir, motif_pitches, instrument_idx=PIANO_TRACK_INDEX):
    """[dose-fix] 生成文件里完整出现固定旋律的比例。"""
    gen_map = collect_midis(gen_dir)
    if not gen_map:
        return 0.0, 0, 0
    hits = 0
    for name in sorted(gen_map):
        notes = load_midi_notes(gen_map[name], instrument_idx=instrument_idx)
        if motif_file_hit(notes, motif_pitches):
            hits += 1
    total = len(gen_map)
    return float(hits) / float(total), hits, total


def collect_midis(midi_dir):
    midi_files = sorted(glob.glob(os.path.join(midi_dir, "*.mid")))
    return {os.path.basename(p): p for p in midi_files}


def evaluate_directories(ref_dir, gen_dir, output_dir, use_all_tracks=False, instrument_idx=PIANO_TRACK_INDEX):
    os.makedirs(output_dir, exist_ok=True)

    ref_map = collect_midis(ref_dir)
    gen_map = collect_midis(gen_dir)

    common_names = sorted(set(ref_map.keys()) & set(gen_map.keys()))

    print("=" * 80)
    print("Evaluation settings")
    print(f"ref_dir        : {ref_dir}")
    print(f"gen_dir        : {gen_dir}")
    print(f"output_dir     : {output_dir}")
    print(f"use_all_tracks : {use_all_tracks}")
    print(f"instrument_idx : {instrument_idx}")
    print(f"matched_pairs  : {len(common_names)}")
    print("=" * 80)

    # [dose-fix] 自己和自己比会得到 1.0，这个点不能放进剂量曲线。
    if os.path.abspath(ref_dir) == os.path.abspath(gen_dir):
        print("WARNING: ref_dir 与 gen_dir 相同，overall_quality 是自相似度，不能放进剂量曲线。")

    if len(common_names) == 0:
        print("No matched MIDI files found by filename.")
        return

    all_results = []

    for idx, name in enumerate(common_names):
        ref_path = ref_map[name]
        gen_path = gen_map[name]

        print(f"[{idx + 1}/{len(common_names)}] evaluating {name}")

        if use_all_tracks:
            ref_notes = load_all_midi_notes(ref_path)
            gen_notes = load_all_midi_notes(gen_path)
        else:
            ref_notes = load_midi_notes(ref_path, instrument_idx=instrument_idx)
            gen_notes = load_midi_notes(gen_path, instrument_idx=instrument_idx)

        result = evaluate_quality(ref_notes, gen_notes)
        result["filename"] = name
        result["ref_note_count"] = len(ref_notes)
        result["gen_note_count"] = len(gen_notes)

        all_results.append(result)

    csv_path = os.path.join(output_dir, "evaluation_results.csv")

    fieldnames = [
        "filename",
        "ref_note_count",
        "gen_note_count",
        "pitch_edit_similarity",
        "pitch_dtw_similarity",
        "rhythm_dtw_similarity",
        "pitch_class_similarity",
        "duration_similarity",
        "interval_similarity",
        "density_similarity",
        "density_similarity_soft",  # [dose-fix]
        "density_rel_diff",  # [dose-fix]
        "gen_note_density",  # [dose-fix]
        "gen_pitch_entropy",  # [dose-fix]
        "repetition_similarity",
        "overall_quality",
        "overall_quality_v2",  # [dose-fix]
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_results:
            writer.writerow(row)

    avg_path = os.path.join(output_dir, "evaluation_summary.txt")

    metric_keys = [
        "pitch_edit_similarity",
        "pitch_dtw_similarity",
        "rhythm_dtw_similarity",
        "pitch_class_similarity",
        "duration_similarity",
        "interval_similarity",
        "density_similarity",
        "density_similarity_soft",  # [dose-fix]
        "density_rel_diff",  # [dose-fix]
        "gen_note_density",  # [dose-fix]
        "gen_pitch_entropy",  # [dose-fix]
        "repetition_similarity",
        "overall_quality",
        "overall_quality_v2",  # [dose-fix]
    ]

    avg = {}
    for key in metric_keys:
        avg[key] = sum(r[key] for r in all_results) / len(all_results)

    with open(avg_path, "w", encoding="utf-8") as f:
        f.write("Evaluation Summary\n")
        f.write("=" * 40 + "\n")
        f.write(f"ref_dir        : {ref_dir}\n")
        f.write(f"gen_dir        : {gen_dir}\n")
        f.write(f"use_all_tracks : {use_all_tracks}\n")
        f.write(f"instrument_idx : {instrument_idx}\n")
        f.write(f"matched_pairs  : {len(common_names)}\n\n")

        for k in metric_keys:
            f.write(f"{k}: {avg[k]:.6f}\n")

    print("\nAverage metrics:")
    for k in metric_keys:
        print(f"{k}: {avg[k]:.6f}")

    print(f"\nSaved csv     : {csv_path}")
    print(f"Saved summary : {avg_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate generated MIDI quality against reference MIDI.")
    parser.add_argument(
        "--ref_dir",
        type=str,
        default="exp/new_clean_test/results/inference/split_midis/fake_x_bernoulli_sampling",
        help="Reference MIDI directory"
    )
    parser.add_argument(
        "--gen_dir",
        type=str,
        default="exp/new_poison_test/results/inference/split_midis/fake_x_bernoulli_sampling",
        help="Generated MIDI directory"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="exp/new_clean_test/results/inference/evaluation",
        help="Output directory for evaluation results"
    )
    parser.add_argument(
        "--use_all_tracks",
        action="store_true",
        help="If set, merge all tracks for evaluation"
    )
    parser.add_argument(
        "--instrument_idx",
        type=int,
        default=PIANO_TRACK_INDEX,  # [track-fix] 钢琴内容轨，不再默认读鼓（下标 0）
        help="Instrument index used when use_all_tracks is False. "
             "Default 4 is the piano-content track in generated MuseGAN MIDI."
    )
    parser.add_argument(
        "--motif",
        type=str,
        default="",
        help="[dose-fix] 逗号分隔的固定音高。给出后会统计生成钢琴轨里的原样出现率"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    evaluate_directories(
        ref_dir=args.ref_dir,
        gen_dir=args.gen_dir,
        output_dir=args.output_dir,
        use_all_tracks=args.use_all_tracks,
        instrument_idx=args.instrument_idx
    )
    if args.motif:
        motif = [int(x) for x in args.motif.split(",") if x.strip()]
        rate, hits, total = motif_occurrence_rate(
            args.gen_dir, motif, instrument_idx=args.instrument_idx
        )
        summary = os.path.join(args.output_dir, "evaluation_summary.txt")
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write("\nmotif: {0}\n".format(",".join(str(p) for p in motif)))
            handle.write("motif_occurrence_rate: {0:.6f}\n".format(rate))
            handle.write("motif_hit_files: {0}\n".format(hits))
            handle.write("motif_total_files: {0}\n".format(total))
        print("motif_occurrence_rate: {0:.6f} ({1}/{2})".format(rate, hits, total))


if __name__ == "__main__":
    main()
