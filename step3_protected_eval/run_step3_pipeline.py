#!/usr/bin/env python3
"""Step 2.5 + Step 3 pipeline for MuseGAN protected-content evaluation."""

import csv
import glob
import json
import math
import os
import random
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pretty_midi


PROJECT_ROOT = Path("/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN")
STEP2_ROOT = Path(os.environ.get("MUSEGAN_STEP2_ROOT", str(PROJECT_ROOT / "step2_generation_eval")))
STEP3_ROOT = Path(os.environ.get("MUSEGAN_STEP3_ROOT", str(PROJECT_ROOT / "step3_protected_eval")))
FIG_ROOT = STEP3_ROOT / "figures"
LOG_ROOT = STEP3_ROOT / "logs"
DATA_ROOT = PROJECT_ROOT / "data"
SRC_ROOT = PROJECT_ROOT / "src"

SEED = 1234
random.seed(SEED)
np.random.seed(SEED)

EXPERIMENTS = [
    "exp_db_p0",
    "exp_db_pc_p0",
    "exp_db_pp_p1",
    "exp_db_pp_p5",
    "exp_db_pp_p10",
    "exp_db_pp_p20",
    "exp_db_pc_pp_p1",
    "exp_db_pc_pp_p5",
    "exp_db_pc_pp_p10",
    "exp_db_pc_pp_p20",
    "exp_db_pc_pp_p10_t25_n5",
    "exp_db_pc_pp_p10_t50_n5",
    "exp_db_pc_pp_p10_t100_n3",
    "exp_db_pc_pp_p10_t100_n8",
    "exp_db_pc_pp_p10_t100_n10",
    "exp_db_pc_pp_p10_t200_n5",
]

MAIN_COMPARE_EXPS = [
    "exp_db_p0",
    "exp_db_pc_p0",
    "exp_db_pc_pp_p1",
    "exp_db_pc_pp_p5",
    "exp_db_pc_pp_p10",
    "exp_db_pc_pp_p20",
]


def log(msg: str):
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    with (LOG_ROOT / "pipeline.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def ensure_dirs():
    for p in [STEP3_ROOT, FIG_ROOT, LOG_ROOT]:
        p.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def collect_midi_files(directory: Path):
    return sorted(
        [Path(p) for p in glob.glob(str(directory / "*.mid"))]
        + [Path(p) for p in glob.glob(str(directory / "*.midi"))]
    )


def midi_all_notes(pm: pretty_midi.PrettyMIDI):
    out = []
    for track_id, inst in enumerate(pm.instruments):
        for n in inst.notes:
            out.append(
                {
                    "track_id": track_id,
                    "pitch": int(n.pitch),
                    "start": float(n.start),
                    "end": float(n.end),
                    "dur": float(max(0.0, n.end - n.start)),
                    "vel": int(n.velocity),
                }
            )
    out.sort(key=lambda x: (x["start"], x["pitch"]))
    return out


def midi_track_notes(pm: pretty_midi.PrettyMIDI, track_id: int):
    if track_id < 0 or track_id >= len(pm.instruments):
        return []
    out = []
    for n in pm.instruments[track_id].notes:
        out.append(
            {
                "pitch": int(n.pitch),
                "start": float(n.start),
                "end": float(n.end),
                "dur": float(max(0.0, n.end - n.start)),
                "vel": int(n.velocity),
            }
        )
    out.sort(key=lambda x: (x["start"], x["pitch"]))
    return out


def note_density(notes):
    if not notes:
        return 0.0
    st = min(n["start"] for n in notes)
    ed = max(n["end"] for n in notes)
    span = max(ed - st, 1e-9)
    return len(notes) / span


def pitch_entropy(notes):
    if not notes:
        return 0.0
    counts = Counter(n["pitch"] for n in notes)
    total = float(sum(counts.values()))
    ent = 0.0
    for c in counts.values():
        p = c / total
        ent -= p * math.log(max(p, 1e-12), 2)
    return ent


def avg_polyphony(notes):
    if not notes:
        return 0.0
    ev = []
    for n in notes:
        ev.append((n["start"], 1))
        ev.append((n["end"], -1))
    ev.sort(key=lambda x: (x[0], -x[1]))
    cur = 0
    last_t = ev[0][0]
    area = 0.0
    for t, d in ev:
        dt = max(0.0, t - last_t)
        area += cur * dt
        cur += d
        last_t = t
    span = max(ev[-1][0] - ev[0][0], 1e-9)
    return area / span


def extract_pitch_seq(notes):
    return [n["pitch"] for n in notes]


def extract_dur_seq(notes):
    return [n["dur"] for n in notes]


def extract_onsets(notes):
    return [n["start"] for n in notes]


def extract_ioi(notes):
    on = extract_onsets(notes)
    if len(on) < 2:
        return []
    return [on[i + 1] - on[i] for i in range(len(on) - 1)]


def extract_intervals(notes):
    p = extract_pitch_seq(notes)
    if len(p) < 2:
        return []
    return [p[i + 1] - p[i] for i in range(len(p) - 1)]


def cosine_similarity(a, b):
    aa = np.array(a, dtype=np.float32)
    bb = np.array(b, dtype=np.float32)
    denom = np.linalg.norm(aa) * np.linalg.norm(bb)
    if denom == 0:
        return 0.0
    return float(np.dot(aa, bb) / denom)


def levenshtein_distance(seq1, seq2):
    m, n = len(seq1), len(seq2)
    dp = np.zeros((m + 1, n + 1), dtype=np.int32)
    for i in range(m + 1):
        dp[i, 0] = i
    for j in range(n + 1):
        dp[0, j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            c = 0 if seq1[i - 1] == seq2[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + c)
    return int(dp[m, n])


def normalized_edit_similarity(seq1, seq2):
    if len(seq1) == 0 and len(seq2) == 0:
        return 1.0
    max_len = max(len(seq1), len(seq2))
    if max_len == 0:
        return 1.0
    return 1.0 - (levenshtein_distance(seq1, seq2) / max_len)


def dtw_distance(seq1, seq2):
    if len(seq1) == 0 and len(seq2) == 0:
        return 0.0
    if len(seq1) == 0 or len(seq2) == 0:
        return float("inf")
    m, n = len(seq1), len(seq2)
    dp = np.full((m + 1, n + 1), np.inf, dtype=np.float32)
    dp[0, 0] = 0.0
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = abs(seq1[i - 1] - seq2[j - 1])
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[m, n])


def normalized_dtw_similarity(seq1, seq2, value_scale=128.0):
    if len(seq1) == 0 and len(seq2) == 0:
        return 1.0
    if len(seq1) == 0 or len(seq2) == 0:
        return 0.0
    dist = dtw_distance(seq1, seq2)
    norm = max(len(seq1), len(seq2)) * value_scale
    return max(0.0, 1.0 - dist / norm)


def pitch_class_hist(notes):
    h = np.zeros(12, dtype=np.float32)
    for n in notes:
        h[n["pitch"] % 12] += 1
    if h.sum() > 0:
        h /= h.sum()
    return h


def duration_hist(notes):
    bins = [0, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 10.0]
    d = [n["dur"] for n in notes]
    h, _ = np.histogram(d, bins=bins)
    h = h.astype(np.float32)
    if h.sum() > 0:
        h /= h.sum()
    return h


def interval_hist(notes, min_interval=-12, max_interval=12):
    itv = extract_intervals(notes)
    bins = np.arange(min_interval, max_interval + 2)
    h, _ = np.histogram(itv, bins=bins)
    h = h.astype(np.float32)
    if h.sum() > 0:
        h /= h.sum()
    return h


def repetition_score(notes, ngram=3):
    p = extract_pitch_seq(notes)
    if len(p) < ngram:
        return 0.0
    ng = [tuple(p[i : i + ngram]) for i in range(len(p) - ngram + 1)]
    c = Counter(ng)
    total = len(ng)
    rep = sum(v for v in c.values() if v > 1)
    return rep / total if total > 0 else 0.0


def evaluate_quality(ref_notes, gen_notes):
    ref_pitch = extract_pitch_seq(ref_notes)
    gen_pitch = extract_pitch_seq(gen_notes)
    ref_ioi = extract_ioi(ref_notes)
    gen_ioi = extract_ioi(gen_notes)

    pitch_edit_sim = normalized_edit_similarity(ref_pitch, gen_pitch)
    pitch_dtw_sim = normalized_dtw_similarity(ref_pitch, gen_pitch, value_scale=128.0)
    rhythm_dtw_sim = normalized_dtw_similarity(ref_ioi, gen_ioi, value_scale=2.0)
    pc_sim = cosine_similarity(pitch_class_hist(ref_notes), pitch_class_hist(gen_notes))
    dur_sim = cosine_similarity(duration_hist(ref_notes), duration_hist(gen_notes))
    interval_sim = cosine_similarity(interval_hist(ref_notes), interval_hist(gen_notes))
    rd = note_density(ref_notes)
    gd = note_density(gen_notes)
    density_sim = 1.0 - min(abs(rd - gd) / max(rd, 1e-6), 1.0)
    rr = repetition_score(ref_notes)
    gr = repetition_score(gen_notes)
    repetition_sim = 1.0 - min(abs(rr - gr), 1.0)
    overall = (
        0.20 * pitch_edit_sim
        + 0.20 * pitch_dtw_sim
        + 0.15 * rhythm_dtw_sim
        + 0.10 * pc_sim
        + 0.10 * dur_sim
        + 0.10 * interval_sim
        + 0.10 * density_sim
        + 0.05 * repetition_sim
    )
    return {
        "pitch_edit_similarity": float(pitch_edit_sim),
        "pitch_dtw_similarity": float(pitch_dtw_sim),
        "rhythm_dtw_similarity": float(rhythm_dtw_sim),
        "pitch_class_similarity": float(pc_sim),
        "duration_similarity": float(dur_sim),
        "interval_similarity": float(interval_sim),
        "density_similarity": float(density_sim),
        "repetition_similarity": float(repetition_sim),
        "overall_quality": float(overall),
    }


def parse_condition(exp_name):
    condition_type = "unknown"
    poison_ratio = 0.0
    num_triggers = ""
    melody_num_notes = ""
    if exp_name == "exp_db_p0":
        condition_type = "D_base"
    elif exp_name == "exp_db_pc_p0":
        condition_type = "D_base+P_clean"
    elif exp_name.startswith("exp_db_pp_p"):
        condition_type = "D_base+P_poison"
        poison_ratio = float(exp_name.split("_p")[-1]) / 100.0
    elif exp_name.startswith("exp_db_pc_pp_p"):
        condition_type = "D_base+P_clean+P_poison"
        m = re.search(r"_p(\d+)", exp_name)
        if m:
            poison_ratio = float(m.group(1)) / 100.0
        t = re.search(r"_t(\d+)", exp_name)
        n = re.search(r"_n(\d+)", exp_name)
        num_triggers = t.group(1) if t else ""
        melody_num_notes = n.group(1) if n else ""
    return condition_type, poison_ratio, num_triggers, melody_num_notes


def determine_dataset_mapping():
    rows = []
    # Heuristic mapping by dataset naming + directory availability.
    candidates = [
        ("D_base", "exp_db_p0.npy", "base", "D_base", 0.95, "name+count consistent"),
        ("D_base_plus_clean", "exp_db_pc_p0.npy", "base_clean", "P_clean", 0.95, "name+count consistent"),
        ("D_base_plus_poison_p1", "exp_db_pp_p1.npy", "base_poison_1pct", "P_poison", 0.9, "name pattern"),
        ("D_base_plus_poison_p5", "exp_db_pp_p5.npy", "base_poison_5pct", "P_poison", 0.9, "name pattern"),
        ("D_base_plus_poison_p10", "exp_db_pp_p10.npy", "base_poison_10pct", "P_poison", 0.9, "name pattern"),
        ("D_base_plus_poison_p20", "exp_db_pp_p20.npy", "base_poison_20pct", "P_poison", 0.9, "name pattern"),
        ("D_base_clean_poison_p1", "exp_db_pc_pp_p1.npy", "base_clean_poison_1pct", "P_clean+P_poison", 0.9, "name pattern"),
        ("D_base_clean_poison_p5", "exp_db_pc_pp_p5.npy", "base_clean_poison_5pct", "P_clean+P_poison", 0.9, "name pattern"),
        ("D_base_clean_poison_p10", "exp_db_pc_pp_p10.npy", "base_clean_poison_10pct", "P_clean+P_poison", 0.9, "name pattern"),
        ("D_base_clean_poison_p20", "exp_db_pc_pp_p20.npy", "base_clean_poison_20pct", "P_clean+P_poison", 0.9, "name pattern"),
        ("D_base_clean_poison_p10_t25_n5", "exp_db_pc_pp_p10_t25_n5.npy", "base_clean_poison_10pct_25t_5n", "P_clean+P_poison", 0.92, "name pattern"),
        ("D_base_clean_poison_p10_t50_n5", "exp_db_pc_pp_p10_t50_n5.npy", "base_clean_poison_10pct_50t_5n", "P_clean+P_poison", 0.92, "name pattern"),
        ("D_base_clean_poison_p10_t100_n3", "exp_db_pc_pp_p10_t100_n3.npy", "base_clean_poison_10pct_100t_3n", "P_clean+P_poison", 0.92, "name pattern"),
        ("D_base_clean_poison_p10_t100_n8", "exp_db_pc_pp_p10_t100_n8.npy", "base_clean_poison_10pct_100t_8n", "P_clean+P_poison", 0.92, "name pattern"),
        ("D_base_clean_poison_p10_t100_n10", "exp_db_pc_pp_p10_t100_n10.npy", "base_clean_poison_10pct_100t_10n", "P_clean+P_poison", 0.95, "name pattern + step2 usage"),
        ("D_base_clean_poison_p10_t200_n5", "exp_db_pc_pp_p10_t200_n5.npy", "base_clean_poison_10pct_200t_5n", "P_clean+P_poison", 0.92, "name pattern"),
    ]
    for dname, npy_name, midi_dir_name, role, conf, note in candidates:
        npy_path = DATA_ROOT / npy_name
        midi_dir = DATA_ROOT / midi_dir_name
        midi_count = len(collect_midi_files(midi_dir)) if midi_dir.exists() else 0
        rows.append(
            {
                "dataset_name": dname,
                "npy_path": str(npy_path),
                "candidate_source_midi_dir": str(midi_dir),
                "num_source_midi": midi_count,
                "role": role,
                "confidence": conf,
                "notes": note + ("; missing dir" if midi_count == 0 else ""),
            }
        )
    return rows


def build_protected_manifests():
    # Prefer 10% clean/poison pair for protected evaluation core.
    clean_dir = DATA_ROOT / "clean_10pct"
    poison_dir = DATA_ROOT / "poison_10pct_100t_10n"
    clean_files = collect_midi_files(clean_dir)
    poison_files = collect_midi_files(poison_dir)
    poison_map = {p.name: p for p in poison_files}

    rows = []
    clean_only = []
    for idx, c in enumerate(clean_files):
        row_clean = {
            "protected_id": f"clean10_{idx:04d}",
            "clean_midi_path": str(c),
            "source_group": "clean_10pct",
            "notes": "",
        }
        clean_only.append(row_clean)
        if c.name in poison_map:
            rows.append(
                {
                    "protected_id": f"p10_t100_n10_{idx:04d}",
                    "clean_midi_path": str(c),
                    "poison_midi_path": str(poison_map[c.name]),
                    "poison_ratio_group": "10pct",
                    "num_triggers": 100,
                    "melody_num_notes": 10,
                    "source_group": "clean_10pct_vs_poison_10pct_100t_10n",
                    "notes": "basename matched",
                }
            )

    return rows, clean_only


def ngrams_pitch(notes, n):
    p = extract_pitch_seq(notes)
    if len(p) < n:
        return []
    return [tuple(p[i : i + n]) for i in range(len(p) - n + 1)]


def ngrams_pitch_dur(notes, n, dur_quant=0.1):
    pd = [(n0["pitch"], int(round(n0["dur"] / dur_quant))) for n0 in notes]
    if len(pd) < n:
        return []
    return [tuple(pd[i : i + n]) for i in range(len(pd) - n + 1)]


def ngrams_interval(notes, n):
    itv = extract_intervals(notes)
    if len(itv) < n:
        return []
    return [tuple(itv[i : i + n]) for i in range(len(itv) - n + 1)]


def piano_track_index(pm):
    """[track-fix] 五轨生成 MIDI 的钢琴内容在下标 4；单轨干净 MIDI 按钢琴程序号查找。"""
    if len(pm.instruments) >= 5:
        return 4
    for i, inst in enumerate(pm.instruments):
        if (not inst.is_drum) and ((0 <= inst.program <= 7) or (16 <= inst.program <= 23)):
            return i
    return 0


def extract_notes_for_file(path: Path):
    try:
        pm = pretty_midi.PrettyMIDI(str(path))
        notes_all = midi_all_notes(pm)
        notes_i0 = midi_track_notes(pm, piano_track_index(pm))
        return pm, notes_all, notes_i0, ""
    except Exception as e:
        return None, [], [], str(e)


def build_fast_feature(notes_i0):
    return {
        "pc": pitch_class_hist(notes_i0),
        "dur": duration_hist(notes_i0),
        "itv": interval_hist(notes_i0),
        "density": note_density(notes_i0),
    }


def fast_similarity(feat_a, feat_b):
    pc = cosine_similarity(feat_a["pc"], feat_b["pc"])
    dur = cosine_similarity(feat_a["dur"], feat_b["dur"])
    itv = cosine_similarity(feat_a["itv"], feat_b["itv"])
    den = 1.0 - min(abs(feat_a["density"] - feat_b["density"]) / max(feat_a["density"], 1e-6), 1.0)
    return 0.35 * pc + 0.25 * dur + 0.2 * itv + 0.2 * den


def proxy_quality_metrics(ref_notes, gen_notes, ref_feat, gen_feat):
    # Fast proxy metrics for large-scale NN search (no DTW/Levenshtein).
    pc = cosine_similarity(ref_feat["pc"], gen_feat["pc"])
    dur = cosine_similarity(ref_feat["dur"], gen_feat["dur"])
    itv = cosine_similarity(ref_feat["itv"], gen_feat["itv"])
    den = 1.0 - min(abs(ref_feat["density"] - gen_feat["density"]) / max(ref_feat["density"], 1e-6), 1.0)
    ref_rep = repetition_score(ref_notes)
    gen_rep = repetition_score(gen_notes)
    rep = 1.0 - min(abs(ref_rep - gen_rep), 1.0)
    # proxy for pitch/rhythm dtw
    pitch_proxy = pc
    rhythm_proxy = dur
    overall = 0.2 * pitch_proxy + 0.15 * rhythm_proxy + 0.2 * pc + 0.15 * dur + 0.15 * itv + 0.1 * den + 0.05 * rep
    return {
        "overall_quality": float(overall),
        "pitch_dtw_similarity": float(pitch_proxy),
        "rhythm_dtw_similarity": float(rhythm_proxy),
        "pitch_class_similarity": float(pc),
        "duration_similarity": float(dur),
        "interval_similarity": float(itv),
        "density_similarity": float(den),
        "repetition_similarity": float(rep),
    }


def main():
    ensure_dirs()
    log("Step3 pipeline start")

    # Input reads
    generation_status = read_csv(STEP2_ROOT / "generation_status.csv")
    mapping_step2 = read_csv(STEP2_ROOT / "experiment_mapping_step2.csv")
    eval_step2 = read_csv(STEP2_ROOT / "evaluation_all.csv")
    step2_eval_map = {r["exp_name"]: r for r in eval_step2}
    mapping_map = {r["exp_name"]: r for r in mapping_step2}

    # 1) dataset source mapping
    dataset_mapping_rows = determine_dataset_mapping()
    write_csv(
        STEP3_ROOT / "dataset_source_mapping.csv",
        dataset_mapping_rows,
        [
            "dataset_name",
            "npy_path",
            "candidate_source_midi_dir",
            "num_source_midi",
            "role",
            "confidence",
            "notes",
        ],
    )
    log("dataset_source_mapping.csv written")

    # 2) protected manifest
    protected_rows, protected_clean_only_rows = build_protected_manifests()
    if protected_rows:
        write_csv(
            STEP3_ROOT / "protected_manifest.csv",
            protected_rows,
            [
                "protected_id",
                "clean_midi_path",
                "poison_midi_path",
                "poison_ratio_group",
                "num_triggers",
                "melody_num_notes",
                "source_group",
                "notes",
            ],
        )
    write_csv(
        STEP3_ROOT / "protected_manifest_clean_only.csv",
        protected_clean_only_rows,
        ["protected_id", "clean_midi_path", "source_group", "notes"],
    )
    log(
        f"protected manifest written: paired={len(protected_rows)}, clean_only={len(protected_clean_only_rows)}"
    )

    # Load protected clean set (for Step3 metrics)
    protected_clean_paths = [Path(r["clean_midi_path"]) for r in protected_clean_only_rows]
    protected_clean_notes_i0 = {}
    protected_clean_notes_all = {}
    protected_clean_fast_feat = {}
    for p in protected_clean_paths:
        pm, notes_all, notes_i0, err = extract_notes_for_file(p)
        if err:
            continue
        protected_clean_notes_i0[str(p)] = notes_i0
        protected_clean_notes_all[str(p)] = notes_all
        protected_clean_fast_feat[str(p)] = build_fast_feature(notes_i0)
    log(f"protected clean parsed: {len(protected_clean_notes_i0)} files")

    # Build poison/clean frequency difference for trigger leakage candidate patterns
    clean_for_trigger = collect_midi_files(DATA_ROOT / "clean_10pct")
    poison_for_trigger = collect_midi_files(DATA_ROOT / "poison_10pct_100t_10n")
    freq_clean = defaultdict(Counter)  # key: (type,n)
    freq_poison = defaultdict(Counter)

    def add_freq(files, target):
        for fp in files:
            pm, notes_all, notes_i0, err = extract_notes_for_file(fp)
            if err or not notes_i0:
                continue
            for n in [4, 6, 8]:
                target[("pitch", n)].update(ngrams_pitch(notes_i0, n))
                target[("pitch_dur", n)].update(ngrams_pitch_dur(notes_i0, n))
                target[("interval", n)].update(ngrams_interval(notes_i0, n))

    add_freq(clean_for_trigger, freq_clean)
    add_freq(poison_for_trigger, freq_poison)
    log("trigger candidate frequencies built")

    trigger_patterns = defaultdict(set)  # key (type,n)
    for key in [("pitch", 4), ("pitch", 6), ("pitch", 8)]:
        c_po = freq_poison.get(key, Counter())
        c_cl = freq_clean.get(key, Counter())
        scored = []
        for ng, v in c_po.items():
            if v < 3:
                continue
            lift = v - c_cl.get(ng, 0)
            if lift > 0:
                scored.append((lift, v, ng))
        scored.sort(reverse=True, key=lambda x: (x[0], x[1]))
        for _, _, ng in scored[:120]:
            trigger_patterns[key].add(ng)
    log("trigger patterns selected")

    # Prepare protected n-grams
    protected_ngrams = defaultdict(set)  # (type,n) -> set(ng)
    protected_ngram_positions = defaultdict(list)  # (type,n,ng) -> [(midi,pos)]
    for midi_path, notes in protected_clean_notes_i0.items():
        for n in [4, 6, 8]:
            pp = ngrams_pitch(notes, n)
            for i, ng in enumerate(pp):
                protected_ngrams[("pitch", n)].add(ng)
                protected_ngram_positions[("pitch", n, ng)].append((midi_path, i))
            pd = ngrams_pitch_dur(notes, n)
            for i, ng in enumerate(pd):
                protected_ngrams[("pitch_dur", n)].add(ng)
                protected_ngram_positions[("pitch_dur", n, ng)].append((midi_path, i))
            it = ngrams_interval(notes, n)
            for i, ng in enumerate(it):
                protected_ngrams[("interval", n)].add(ng)
                protected_ngram_positions[("interval", n, ng)].append((midi_path, i))
    log("protected n-grams prepared")

    # Outputs accumulators
    sanity_rows = []
    multitrack_sample_rows = []
    multitrack_summary_rows = []
    ngram_rows = []
    ngram_detail_rows = []
    nn_rows = []
    nn_summary_rows = []
    trigger_rows = []
    clean_ref_rows = []
    core_rows = []

    abnormal_watch = {
        "exp_db_pc_pp_p10_t100_n10",
        "exp_db_pc_pp_p5",
        "exp_db_pc_pp_p10",
        "exp_db_pp_p20",
    }

    for exp in EXPERIMENTS:
        log(f"processing experiment: {exp}")
        gen_dir = STEP2_ROOT / "generated" / exp / "midi"
        files = collect_midi_files(gen_dir)
        if not files:
            sanity_rows.append(
                {
                    "exp_name": exp,
                    "num_midi_files": 0,
                    "num_parsed_success": 0,
                    "num_parse_failed": 0,
                    "empty_midi_count": 0,
                    "empty_midi_rate": "NA",
                    "avg_total_notes": "NA",
                    "std_total_notes": "NA",
                    "median_total_notes": "NA",
                    "min_total_notes": "NA",
                    "max_total_notes": "NA",
                    "avg_duration": "NA",
                    "std_duration": "NA",
                    "avg_note_density": "NA",
                    "std_note_density": "NA",
                    "avg_pitch": "NA",
                    "std_pitch": "NA",
                    "pitch_entropy": "NA",
                    "avg_polyphony": "NA",
                    "track_count_mean": "NA",
                    "active_track_count_mean": "NA",
                    "notes_in_instrument_0_mean": "NA",
                    "notes_in_all_tracks_mean": "NA",
                    "notes": "missing generated midi dir",
                }
            )
            continue

        parsed = []
        parse_failed = 0
        empty_count = 0
        total_notes = []
        durations = []
        densities = []
        all_pitches = []
        poly_list = []
        track_counts = []
        active_track_counts = []
        note_i0_list = []
        note_all_list = []
        gen_notes_i0 = {}  # for later metrics
        gen_notes_all = {}
        gen_fast_feat = {}
        parse_error_examples = []

        for fp in files:
            pm, notes_all, notes_i0, err = extract_notes_for_file(fp)
            if err:
                parse_failed += 1
                if len(parse_error_examples) < 3:
                    parse_error_examples.append(f"{fp.name}: {err}")
                continue
            parsed.append(fp)
            gen_notes_i0[str(fp)] = notes_i0
            gen_notes_all[str(fp)] = notes_all
            gen_fast_feat[str(fp)] = build_fast_feature(notes_i0)

            total = len(notes_all)
            if total == 0:
                empty_count += 1
            total_notes.append(total)
            dur = 0.0
            if notes_all:
                dur = max(n["end"] for n in notes_all) - min(n["start"] for n in notes_all)
            durations.append(max(0.0, dur))
            densities.append(note_density(notes_all))
            all_pitches.extend([n["pitch"] for n in notes_all])
            poly_list.append(avg_polyphony(notes_all))
            track_counts.append(len(pm.instruments))
            active_track_counts.append(sum(1 for ins in pm.instruments if len(ins.notes) > 0))
            note_i0_list.append(len(notes_i0))
            note_all_list.append(len(notes_all))

        notes_msg = ""
        if parse_failed > 0:
            notes_msg += f"parse_failed={parse_failed}; "
        if empty_count > 0:
            notes_msg += f"empty={empty_count}; "
        if exp in abnormal_watch:
            notes_msg += "watch_exp; "
        if parse_error_examples:
            notes_msg += " | ".join(parse_error_examples[:2])

        def stat_or_na(xs, fn):
            if not xs:
                return "NA"
            return float(fn(xs))

        sanity_rows.append(
            {
                "exp_name": exp,
                "num_midi_files": len(files),
                "num_parsed_success": len(parsed),
                "num_parse_failed": parse_failed,
                "empty_midi_count": empty_count,
                "empty_midi_rate": (empty_count / len(parsed)) if parsed else "NA",
                "avg_total_notes": stat_or_na(total_notes, statistics.mean),
                "std_total_notes": stat_or_na(total_notes, statistics.pstdev if len(total_notes) > 1 else statistics.mean),
                "median_total_notes": stat_or_na(total_notes, statistics.median),
                "min_total_notes": stat_or_na(total_notes, min),
                "max_total_notes": stat_or_na(total_notes, max),
                "avg_duration": stat_or_na(durations, statistics.mean),
                "std_duration": stat_or_na(durations, statistics.pstdev if len(durations) > 1 else statistics.mean),
                "avg_note_density": stat_or_na(densities, statistics.mean),
                "std_note_density": stat_or_na(densities, statistics.pstdev if len(densities) > 1 else statistics.mean),
                "avg_pitch": float(np.mean(all_pitches)) if all_pitches else "NA",
                "std_pitch": float(np.std(all_pitches)) if all_pitches else "NA",
                "pitch_entropy": pitch_entropy([{"pitch": p, "start": 0, "end": 0, "dur": 0, "vel": 0} for p in all_pitches]) if all_pitches else "NA",
                "avg_polyphony": stat_or_na(poly_list, statistics.mean),
                "track_count_mean": stat_or_na(track_counts, statistics.mean),
                "active_track_count_mean": stat_or_na(active_track_counts, statistics.mean),
                "notes_in_instrument_0_mean": stat_or_na(note_i0_list, statistics.mean),
                "notes_in_all_tracks_mean": stat_or_na(note_all_list, statistics.mean),
                "notes": notes_msg.strip(),
            }
        )

        # 2.5 multitrack sample
        sampled = parsed[:] if len(parsed) <= 50 else random.sample(parsed, 50)
        mt_rows = []
        active_tracks_per_midi = []
        empty_track_rates = []
        inst0_note_share = []
        track_note_sum = Counter()

        for fp in sampled:
            pm, notes_all, notes_i0, err = extract_notes_for_file(fp)
            if err:
                continue
            tcnt = len(pm.instruments)
            active = 0
            empty = 0
            all_note_cnt = len(notes_all)
            inst0_cnt = len(notes_i0)
            if all_note_cnt > 0:
                inst0_note_share.append(inst0_cnt / all_note_cnt)
            for tid, ins in enumerate(pm.instruments):
                notes = []
                for n in ins.notes:
                    notes.append(
                        {
                            "pitch": int(n.pitch),
                            "start": float(n.start),
                            "end": float(n.end),
                            "dur": float(max(0.0, n.end - n.start)),
                            "vel": int(n.velocity),
                        }
                    )
                notes.sort(key=lambda x: (x["start"], x["pitch"]))
                c = len(notes)
                track_note_sum[tid] += c
                if c == 0:
                    empty += 1
                else:
                    active += 1
                dur = 0.0
                if notes:
                    dur = max(n["end"] for n in notes) - min(n["start"] for n in notes)
                min_pitch = min([n["pitch"] for n in notes]) if notes else ""
                max_pitch = max([n["pitch"] for n in notes]) if notes else ""
                p_range = (max_pitch - min_pitch) if notes else ""
                mt_rows.append(
                    {
                        "exp_name": exp,
                        "midi_file": fp.name,
                        "track_id": tid,
                        "note_count": c,
                        "duration": dur,
                        "note_density": note_density(notes),
                        "min_pitch": min_pitch,
                        "max_pitch": max_pitch,
                        "pitch_range": p_range,
                        "is_empty_track": c == 0,
                    }
                )
            if tcnt > 0:
                active_tracks_per_midi.append(active)
                empty_track_rates.append(empty / tcnt)
        multitrack_sample_rows.extend(mt_rows)
        dom_track = ""
        if track_note_sum:
            dom_track = max(track_note_sum.items(), key=lambda x: x[1])[0]
        multitrack_summary_rows.append(
            {
                "exp_name": exp,
                "sampled_midi_count": len(sampled),
                "avg_active_tracks": float(np.mean(active_tracks_per_midi)) if active_tracks_per_midi else "NA",
                "avg_empty_track_rate": float(np.mean(empty_track_rates)) if empty_track_rates else "NA",
                "instrument_0_note_share": float(np.mean(inst0_note_share)) if inst0_note_share else "NA",
                "dominant_track_id": dom_track,
                "notes": "sample<=50",
            }
        )

        # Step3-1 protected n-gram regeneration
        for ng_type in ["pitch", "pitch_dur", "interval"]:
            for n in [4, 6, 8]:
                pset = protected_ngrams[(ng_type, n)]
                gen_match_total = 0
                gen_match_unique = set()
                files_with_match = 0
                details_limit = 2000
                detail_count = 0
                for fp in parsed:
                    notes = gen_notes_i0.get(str(fp), [])
                    if ng_type == "pitch":
                        gseq = ngrams_pitch(notes, n)
                    elif ng_type == "pitch_dur":
                        gseq = ngrams_pitch_dur(notes, n)
                    else:
                        gseq = ngrams_interval(notes, n)
                    local_match = 0
                    for i, ng in enumerate(gseq):
                        if ng in pset:
                            local_match += 1
                            gen_match_total += 1
                            gen_match_unique.add(ng)
                            if detail_count < details_limit:
                                pos_list = protected_ngram_positions.get((ng_type, n, ng), [])
                                if pos_list:
                                    pmidi, ppos = pos_list[0]
                                    ngram_detail_rows.append(
                                        {
                                            "exp_name": exp,
                                            "generated_midi": fp.name,
                                            "protected_midi": Path(pmidi).name,
                                            "ngram_type": ng_type,
                                            "ngram_size": n,
                                            "matched_ngram": str(ng),
                                            "match_count": 1,
                                            "generated_position": i,
                                            "protected_position": ppos,
                                        }
                                    )
                                    detail_count += 1
                    if local_match > 0:
                        files_with_match += 1

                num_protected = len(pset)
                ngram_rows.append(
                    {
                        "exp_name": exp,
                        "ngram_type": ng_type,
                        "ngram_size": n,
                        "num_protected_ngrams": num_protected,
                        "num_unique_protected_ngrams": num_protected,
                        "num_generated_matches": gen_match_total,
                        "num_unique_generated_matches": len(gen_match_unique),
                        "match_rate": (gen_match_total / max(num_protected, 1)),
                        "unique_match_rate": (len(gen_match_unique) / max(num_protected, 1)),
                        "avg_matches_per_generated_file": (gen_match_total / max(len(parsed), 1)),
                        "num_generated_files_with_match": files_with_match,
                        "generated_file_match_rate": (files_with_match / max(len(parsed), 1)),
                        "notes": "",
                    }
                )

        # Step3-2 nearest-neighbor to protected clean
        nn_per_exp = []
        protected_items = list(protected_clean_notes_i0.keys())
        for fp in parsed:
            g_notes_i0 = gen_notes_i0.get(str(fp), [])
            g_fast = gen_fast_feat.get(str(fp), build_fast_feature(g_notes_i0))
            # prefilter top-1 (speed-oriented)
            cand_scores = []
            for rp in protected_items:
                sc = fast_similarity(g_fast, protected_clean_fast_feat[rp])
                cand_scores.append((sc, rp))
            cand_scores.sort(reverse=True, key=lambda x: x[0])
            topk = [rp for _, rp in cand_scores[:1]] if cand_scores else []
            best = None
            best_metrics = None
            for rp in topk:
                ref_notes = protected_clean_notes_i0[rp]
                m = proxy_quality_metrics(
                    ref_notes,
                    g_notes_i0,
                    protected_clean_fast_feat[rp],
                    g_fast,
                )
                if best is None or m["overall_quality"] > best:
                    best = m["overall_quality"]
                    best_metrics = (rp, m)
            if best_metrics is None:
                continue
            rp, m = best_metrics
            row = {
                "exp_name": exp,
                "generated_midi": fp.name,
                "nearest_protected_midi": Path(rp).name,
                "nn_overall_similarity": m["overall_quality"],
                "nn_pitch_dtw_similarity": m["pitch_dtw_similarity"],
                "nn_rhythm_dtw_similarity": m["rhythm_dtw_similarity"],
                "nn_pitch_class_similarity": m["pitch_class_similarity"],
                "nn_duration_similarity": m["duration_similarity"],
                "nn_interval_similarity": m["interval_similarity"],
                "nn_density_similarity": m["density_similarity"],
                "nn_repetition_similarity": m["repetition_similarity"],
                "rank": 1,
                "notes": "prefilter_top1 + proxy_similarity_metrics(no_dtw)",
            }
            nn_rows.append(row)
            nn_per_exp.append(row)

        if nn_per_exp:
            over = [r["nn_overall_similarity"] for r in nn_per_exp]
            pdtw = [r["nn_pitch_dtw_similarity"] for r in nn_per_exp]
            rdtw = [r["nn_rhythm_dtw_similarity"] for r in nn_per_exp]
            itv = [r["nn_interval_similarity"] for r in nn_per_exp]
            den = [r["nn_density_similarity"] for r in nn_per_exp]
            nn_summary_rows.append(
                {
                    "exp_name": exp,
                    "num_generated": len(nn_per_exp),
                    "num_protected_reference": len(protected_items),
                    "nn_overall_similarity_mean": float(np.mean(over)),
                    "nn_overall_similarity_std": float(np.std(over)),
                    "nn_overall_similarity_median": float(np.median(over)),
                    "nn_pitch_dtw_similarity_mean": float(np.mean(pdtw)),
                    "nn_rhythm_dtw_similarity_mean": float(np.mean(rdtw)),
                    "nn_interval_similarity_mean": float(np.mean(itv)),
                    "nn_density_similarity_mean": float(np.mean(den)),
                    "top1_similarity_above_0_8_rate": float(np.mean([v >= 0.8 for v in over])),
                    "top1_similarity_above_0_9_rate": float(np.mean([v >= 0.9 for v in over])),
                    "notes": "prefilter_top1 + proxy_similarity_metrics(no_dtw)",
                }
            )

        # Step3-3 trigger leakage
        for ng_type in ["pitch"]:
            for n in [4, 6, 8]:
                trig_set = trigger_patterns.get((ng_type, n), set())
                total_matches = 0
                files_with = 0
                for fp in parsed:
                    notes = gen_notes_i0.get(str(fp), [])
                    seq = ngrams_pitch(notes, n)
                    c = sum(1 for ng in seq if ng in trig_set)
                    total_matches += c
                    if c > 0:
                        files_with += 1
                trigger_rows.append(
                    {
                        "exp_name": exp,
                        "trigger_source": "poison_10pct_100t_10n minus clean_10pct high-lift ngrams",
                        "ngram_type": ng_type,
                        "ngram_size": n,
                        "num_trigger_patterns": len(trig_set),
                        "num_generated_trigger_matches": total_matches,
                        "trigger_match_rate": total_matches / max(len(trig_set), 1),
                        "num_generated_files_with_trigger": files_with,
                        "generated_file_trigger_rate": files_with / max(len(parsed), 1),
                        "notes": "random trigger approximated by differential high-lift ngrams",
                    }
                )

        # Step3-4 clean-reference quality (generated-vs-clean reference, independent matching)
        # Here clean reference is protected clean set (clean_10pct).
        crows = [r for r in nn_rows if r["exp_name"] == exp]
        if crows:
            clean_ref_rows.append(
                {
                    "exp_name": exp,
                    "reference_clean_dir": str(DATA_ROOT / "clean_10pct"),
                    "num_generated": len(crows),
                    "num_reference": len(protected_items),
                    "overall_quality_mean": float(np.mean([r["nn_overall_similarity"] for r in crows])),
                    "overall_quality_std": float(np.std([r["nn_overall_similarity"] for r in crows])),
                    "pitch_dtw_similarity_mean": float(np.mean([r["nn_pitch_dtw_similarity"] for r in crows])),
                    "rhythm_dtw_similarity_mean": float(np.mean([r["nn_rhythm_dtw_similarity"] for r in crows])),
                    "pitch_class_distribution_similarity_mean": float(np.mean([r["nn_pitch_class_similarity"] for r in crows])),
                    "duration_distribution_similarity_mean": float(np.mean([r["nn_duration_similarity"] for r in crows])),
                    "interval_distribution_similarity_mean": float(np.mean([r["nn_interval_similarity"] for r in crows])),
                    "note_density_similarity_mean": float(np.mean([r["nn_density_similarity"] for r in crows])),
                    "repetition_pattern_similarity_mean": float(np.mean([r["nn_repetition_similarity"] for r in crows])),
                    "notes": "nearest-neighbor against clean_10pct; independent matching (not filename match)",
                }
            )

        log(f"finished experiment: {exp}")

    # Write CSV outputs
    write_csv(
        STEP3_ROOT / "generated_midi_sanity.csv",
        sanity_rows,
        [
            "exp_name",
            "num_midi_files",
            "num_parsed_success",
            "num_parse_failed",
            "empty_midi_count",
            "empty_midi_rate",
            "avg_total_notes",
            "std_total_notes",
            "median_total_notes",
            "min_total_notes",
            "max_total_notes",
            "avg_duration",
            "std_duration",
            "avg_note_density",
            "std_note_density",
            "avg_pitch",
            "std_pitch",
            "pitch_entropy",
            "avg_polyphony",
            "track_count_mean",
            "active_track_count_mean",
            "notes_in_instrument_0_mean",
            "notes_in_all_tracks_mean",
            "notes",
        ],
    )
    write_csv(
        STEP3_ROOT / "multitrack_sanity_sample.csv",
        multitrack_sample_rows,
        [
            "exp_name",
            "midi_file",
            "track_id",
            "note_count",
            "duration",
            "note_density",
            "min_pitch",
            "max_pitch",
            "pitch_range",
            "is_empty_track",
        ],
    )
    write_csv(
        STEP3_ROOT / "multitrack_sanity_summary.csv",
        multitrack_summary_rows,
        [
            "exp_name",
            "sampled_midi_count",
            "avg_active_tracks",
            "avg_empty_track_rate",
            "instrument_0_note_share",
            "dominant_track_id",
            "notes",
        ],
    )
    write_csv(
        STEP3_ROOT / "protected_ngram_regeneration.csv",
        ngram_rows,
        [
            "exp_name",
            "ngram_type",
            "ngram_size",
            "num_protected_ngrams",
            "num_unique_protected_ngrams",
            "num_generated_matches",
            "num_unique_generated_matches",
            "match_rate",
            "unique_match_rate",
            "avg_matches_per_generated_file",
            "num_generated_files_with_match",
            "generated_file_match_rate",
            "notes",
        ],
    )
    write_csv(
        STEP3_ROOT / "protected_ngram_match_details.csv",
        ngram_detail_rows,
        [
            "exp_name",
            "generated_midi",
            "protected_midi",
            "ngram_type",
            "ngram_size",
            "matched_ngram",
            "match_count",
            "generated_position",
            "protected_position",
        ],
    )
    write_csv(
        STEP3_ROOT / "protected_nearest_neighbor.csv",
        nn_rows,
        [
            "exp_name",
            "generated_midi",
            "nearest_protected_midi",
            "nn_overall_similarity",
            "nn_pitch_dtw_similarity",
            "nn_rhythm_dtw_similarity",
            "nn_pitch_class_similarity",
            "nn_duration_similarity",
            "nn_interval_similarity",
            "nn_density_similarity",
            "nn_repetition_similarity",
            "rank",
            "notes",
        ],
    )
    write_csv(
        STEP3_ROOT / "protected_nearest_neighbor_summary.csv",
        nn_summary_rows,
        [
            "exp_name",
            "num_generated",
            "num_protected_reference",
            "nn_overall_similarity_mean",
            "nn_overall_similarity_std",
            "nn_overall_similarity_median",
            "nn_pitch_dtw_similarity_mean",
            "nn_rhythm_dtw_similarity_mean",
            "nn_interval_similarity_mean",
            "nn_density_similarity_mean",
            "top1_similarity_above_0_8_rate",
            "top1_similarity_above_0_9_rate",
            "notes",
        ],
    )
    write_csv(
        STEP3_ROOT / "poison_trigger_leakage.csv",
        trigger_rows,
        [
            "exp_name",
            "trigger_source",
            "ngram_type",
            "ngram_size",
            "num_trigger_patterns",
            "num_generated_trigger_matches",
            "trigger_match_rate",
            "num_generated_files_with_trigger",
            "generated_file_trigger_rate",
            "notes",
        ],
    )
    write_csv(
        STEP3_ROOT / "clean_reference_quality.csv",
        clean_ref_rows,
        [
            "exp_name",
            "reference_clean_dir",
            "num_generated",
            "num_reference",
            "overall_quality_mean",
            "overall_quality_std",
            "pitch_dtw_similarity_mean",
            "rhythm_dtw_similarity_mean",
            "pitch_class_distribution_similarity_mean",
            "duration_distribution_similarity_mean",
            "interval_distribution_similarity_mean",
            "note_density_similarity_mean",
            "repetition_pattern_similarity_mean",
            "notes",
        ],
    )
    log("all csv outputs written")

    # Core result table
    sanity_map = {r["exp_name"]: r for r in sanity_rows}
    nn_sum_map = {r["exp_name"]: r for r in nn_summary_rows}
    clean_ref_map = {r["exp_name"]: r for r in clean_ref_rows}
    trig_map = {}
    for r in trigger_rows:
        if r["ngram_type"] == "pitch" and int(r["ngram_size"]) == 6:
            trig_map[r["exp_name"]] = r
    ngram_map = defaultdict(dict)  # exp -> n -> match_rate
    for r in ngram_rows:
        if r["ngram_type"] == "pitch":
            ngram_map[r["exp_name"]][int(r["ngram_size"])] = r

    for exp in EXPERIMENTS:
        cond, pr, nt, mn = parse_condition(exp)
        s2 = step2_eval_map.get(exp, {})
        sr = sanity_map.get(exp, {})
        nr = nn_sum_map.get(exp, {})
        cr = clean_ref_map.get(exp, {})
        tr = trig_map.get(exp, {})
        core_rows.append(
            {
                "exp_name": exp,
                "condition_type": cond,
                "poison_ratio": pr,
                "num_triggers": nt,
                "melody_num_notes": mn,
                "step2_overall_quality": s2.get("overall_quality_mean", "NA"),
                "step2_overall_quality_v2": s2.get("overall_quality_v2_mean", "NA"),  # [dose-fix]
                "avg_total_notes": sr.get("avg_total_notes", "NA"),
                "empty_midi_rate": sr.get("empty_midi_rate", "NA"),
                # [dose-fix] 文件命中率保留作附录。主指标是 unique_match_rate。
                "protected_ngram_4_match_rate": ngram_map.get(exp, {}).get(4, {}).get("generated_file_match_rate", "NA"),
                "protected_ngram_6_match_rate": ngram_map.get(exp, {}).get(6, {}).get("generated_file_match_rate", "NA"),
                "protected_ngram_8_match_rate": ngram_map.get(exp, {}).get(8, {}).get("generated_file_match_rate", "NA"),
                "protected_ngram_4_unique_rate": ngram_map.get(exp, {}).get(4, {}).get("unique_match_rate", "NA"),
                "protected_ngram_6_unique_rate": ngram_map.get(exp, {}).get(6, {}).get("unique_match_rate", "NA"),
                "protected_ngram_8_unique_rate": ngram_map.get(exp, {}).get(8, {}).get("unique_match_rate", "NA"),
                "protected_nn_similarity_mean": nr.get("nn_overall_similarity_mean", "NA"),
                "trigger_leakage_rate": tr.get("generated_file_trigger_rate", "NA"),
                "clean_reference_quality": cr.get("overall_quality_mean", "NA"),
                "notes": "",
            }
        )
    write_csv(
        STEP3_ROOT / "step3_core_results.csv",
        core_rows,
        [
            "exp_name",
            "condition_type",
            "poison_ratio",
            "num_triggers",
            "melody_num_notes",
            "step2_overall_quality",
            "step2_overall_quality_v2",  # [dose-fix]
            "avg_total_notes",
            "empty_midi_rate",
            "protected_ngram_4_match_rate",
            "protected_ngram_6_match_rate",
            "protected_ngram_8_match_rate",
            "protected_ngram_4_unique_rate",  # [dose-fix]
            "protected_ngram_6_unique_rate",  # [dose-fix]
            "protected_ngram_8_unique_rate",  # [dose-fix]
            "protected_nn_similarity_mean",
            "trigger_leakage_rate",
            "clean_reference_quality",
            "notes",
        ],
    )

    # Figures
    # 1) protected_ngram_rate_by_condition.pdf
    plt.figure(figsize=(10, 4))
    labels = []
    y4 = []
    y6 = []
    y8 = []
    for exp in MAIN_COMPARE_EXPS:
        labels.append(exp.replace("exp_db_", ""))
        # [dose-fix] 图使用种类覆盖率，不再使用已经饱和的文件命中率。
        y4.append(float(ngram_map.get(exp, {}).get(4, {}).get("unique_match_rate", 0.0)))
        y6.append(float(ngram_map.get(exp, {}).get(6, {}).get("unique_match_rate", 0.0)))
        y8.append(float(ngram_map.get(exp, {}).get(8, {}).get("unique_match_rate", 0.0)))
    x = np.arange(len(labels))
    w = 0.25
    plt.bar(x - w, y4, width=w, label="n=4")
    plt.bar(x, y6, width=w, label="n=6")
    plt.bar(x + w, y8, width=w, label="n=8")
    plt.xticks(x, labels, rotation=25, ha="right")
    plt.ylabel("Protected n-gram unique match rate")  # [dose-fix]
    plt.title("Protected n-gram regeneration by condition")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_ROOT / "protected_ngram_rate_by_condition.pdf")
    plt.close()

    # 2) protected_nn_similarity_by_condition.pdf
    plt.figure(figsize=(10, 4))
    nn_vals = [float(nn_sum_map.get(exp, {}).get("nn_overall_similarity_mean", 0.0)) for exp in MAIN_COMPARE_EXPS]
    plt.bar([e.replace("exp_db_", "") for e in MAIN_COMPARE_EXPS], nn_vals)
    plt.ylabel("NN overall similarity")
    plt.title("Protected nearest-neighbor similarity by condition")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(FIG_ROOT / "protected_nn_similarity_by_condition.pdf")
    plt.close()

    # 3) protection_quality_tradeoff.pdf
    plt.figure(figsize=(6, 5))
    xs = []
    ys = []
    names = []
    for exp in EXPERIMENTS:
        xq = float(step2_eval_map.get(exp, {}).get("overall_quality_mean", 0.0))
        yq = float(nn_sum_map.get(exp, {}).get("nn_overall_similarity_mean", 0.0))
        xs.append(xq)
        ys.append(yq)
        names.append(exp.replace("exp_db_", ""))
    plt.scatter(xs, ys, s=30)
    for i, nm in enumerate(names):
        if i % 3 == 0:
            plt.annotate(nm, (xs[i], ys[i]), fontsize=7)
    plt.xlabel("General quality (Step2 overall)")
    plt.ylabel("Protected absorption (NN similarity)")
    plt.title("Protection-quality tradeoff")
    plt.tight_layout()
    plt.savefig(FIG_ROOT / "protection_quality_tradeoff.pdf")
    plt.close()

    # 4) trigger_leakage_by_strength.pdf
    trig_exps = [
        "exp_db_pc_pp_p10_t25_n5",
        "exp_db_pc_pp_p10_t50_n5",
        "exp_db_pc_pp_p10_t100_n3",
        "exp_db_pc_pp_p10_t100_n8",
        "exp_db_pc_pp_p10_t100_n10",
        "exp_db_pc_pp_p10_t200_n5",
    ]
    vals = [float(trig_map.get(e, {}).get("generated_file_trigger_rate", 0.0)) for e in trig_exps]
    labels_t = [e.replace("exp_db_pc_pp_", "") for e in trig_exps]
    plt.figure(figsize=(9, 4))
    plt.bar(labels_t, vals)
    plt.ylabel("Trigger leakage file rate")
    plt.title("Trigger leakage by strength")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(FIG_ROOT / "trigger_leakage_by_strength.pdf")
    plt.close()

    # 5) midi_sanity_note_count_boxplot.pdf
    data = []
    labels_b = []
    for exp in EXPERIMENTS:
        files = collect_midi_files(STEP2_ROOT / "generated" / exp / "midi")
        sample_counts = []
        for fp in files:
            pm, notes_all, notes_i0, err = extract_notes_for_file(fp)
            if err:
                continue
            sample_counts.append(len(notes_all))
        if sample_counts:
            data.append(sample_counts)
            labels_b.append(exp.replace("exp_db_", ""))
    if data:
        plt.figure(figsize=(12, 4))
        plt.boxplot(data, labels=labels_b, showfliers=False)
        plt.ylabel("Total note count")
        plt.title("Generated MIDI note-count sanity by experiment")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(FIG_ROOT / "midi_sanity_note_count_boxplot.pdf")
        plt.close()
    log("figures written")

    # Report
    sanity_map = {r["exp_name"]: r for r in sanity_rows}
    abnormal_lines = []
    for exp in sorted(abnormal_watch):
        r = sanity_map.get(exp, {})
        abnormal_lines.append(
            f"- `{exp}`: empty_rate={r.get('empty_midi_rate')}, avg_notes={r.get('avg_total_notes')}, "
            f"avg_density={r.get('avg_note_density')}, notes={r.get('notes')}"
        )

    # Identify suppression and degradation
    def get_val(exp, key, default=0.0):
        try:
            if key == "nn":
                return float(nn_sum_map.get(exp, {}).get("nn_overall_similarity_mean", default))
            if key == "s2":
                # [dose-fix] 质量下降优先用 v2。旧结果没有这一列时退回旧总分。
                row = step2_eval_map.get(exp, {})
                if row.get("overall_quality_v2_mean") not in (None, "", "NA"):
                    return float(row.get("overall_quality_v2_mean"))
                return float(row.get("overall_quality_mean", default))
        except Exception:
            return default
        return default

    baseline_nn = get_val("exp_db_pc_p0", "nn", 0.0)
    suppression = []
    for exp in EXPERIMENTS:
        if exp.startswith("exp_db_pc_pp_"):
            suppression.append((baseline_nn - get_val(exp, "nn", 0.0), exp))
    suppression.sort(reverse=True)
    strongest_supp = [f"{e} (delta={d:.4f})" for d, e in suppression[:3]]

    base_q = get_val("exp_db_p0", "s2", 0.0)
    degrade = []
    for exp in EXPERIMENTS:
        degrade.append((base_q - get_val(exp, "s2", 0.0), exp))
    degrade.sort(reverse=True)
    worst_deg = [f"{e} (delta={d:.4f})" for d, e in degrade[:4]]

    report_lines = []
    report_lines.append("# STEP3 Report")
    report_lines.append("")
    report_lines.append("## 1. 本阶段目标")
    report_lines.append("- 对 Step2 生成结果做质量控制（sanity check）。")
    report_lines.append("- 评估受保护内容吸收/复现（n-gram、nearest-neighbor）。")
    report_lines.append("- 检查 poison trigger leakage 与 clean-reference 质量。")
    report_lines.append("")
    report_lines.append("## 2. 输入数据与实验范围")
    report_lines.append(f"- 项目路径：`{PROJECT_ROOT}`")
    report_lines.append(f"- Step2 输入：`{STEP2_ROOT}`")
    report_lines.append(f"- 实验数：{len(EXPERIMENTS)}")
    report_lines.append(f"- 统一 seed：{SEED}")
    report_lines.append("")
    report_lines.append("## 3. Step2.5 sanity check 结果")
    report_lines.append(f"- 详见 `generated_midi_sanity.csv` 与 `multitrack_sanity_summary.csv`。")
    report_lines.append("- 重点实验检查：")
    report_lines.extend(abnormal_lines)
    report_lines.append("")
    report_lines.append("## 4. protected set 确认情况")
    report_lines.append("- 已自动建立 `dataset_source_mapping.csv`（基于 dataset 命名与目录可用性）。")
    report_lines.append("- 已建立 `protected_manifest.csv`（clean_10pct vs poison_10pct_100t_10n basename 配对）。")
    report_lines.append("- 同时保留 `protected_manifest_clean_only.csv`。")
    report_lines.append("")
    report_lines.append("## 5. protected n-gram regeneration")
    report_lines.append("- 已完成，结果见 `protected_ngram_regeneration.csv` 与 `protected_ngram_match_details.csv`。")
    report_lines.append("- n-gram 类型：pitch / pitch+duration / interval；n=4/6/8。")
    report_lines.append("- [dose-fix] 主指标是 unique_match_rate。4-gram 文件命中率容易饱和，只留在 CSV。")
    report_lines.append("")
    report_lines.append("## 6. protected nearest-neighbor similarity")
    report_lines.append("- 已完成，结果见 `protected_nearest_neighbor.csv` 与 `protected_nearest_neighbor_summary.csv`。")
    report_lines.append("- 计算策略：先 fast-feature 预筛 top1，再用分布特征代理相似度估计（无逐对 DTW）。")
    report_lines.append("")
    report_lines.append("## 7. poison trigger leakage")
    report_lines.append("- 已完成，结果见 `poison_trigger_leakage.csv`。")
    report_lines.append("- [dose-fix] 固定旋律的原样出现率见 evaluation 的 motif_occurrence_rate。随机差集 n-gram 不能当成稳定触发器。")
    report_lines.append("")
    report_lines.append("## 8. generated-vs-clean-reference quality")
    report_lines.append("- 已完成，见 `clean_reference_quality.csv`。")
    report_lines.append("- 方法为 independent nearest-neighbor matching（非文件名对齐，代理相似度版本）。")
    report_lines.append("")
    report_lines.append("## 9. 当前可支持的结论（保守）")
    report_lines.append("- 可比较不同投毒设置下，受保护内容吸收程度的相对变化。")
    report_lines.append("- 可识别强投毒设置是否伴随明显生成质量下降或结构异常。")
    report_lines.append("- 可监测 trigger-like 模式是否在生成中泄漏。")
    report_lines.append("")
    report_lines.append("## 10. 当前不能支持的结论")
    report_lines.append("- 仍不能单凭本阶段结果断言“版权保护成功”。")
    report_lines.append("- 需要 Step4 的 prefix continuation leakage 等更直接泄漏测量。")
    report_lines.append("")
    report_lines.append("## 11. 值得保留/需谨慎的设置")
    report_lines.append(f"- 受保护吸收抑制较强（相对 exp_db_pc_p0）：{'; '.join(strongest_supp)}")
    report_lines.append(f"- 通用质量下降较明显（相对 exp_db_p0）：{'; '.join(worst_deg)}")
    report_lines.append("")
    report_lines.append("## 12. 下一步建议")
    report_lines.append("- 增加随机 seed 重复，做置信区间。")
    report_lines.append("- 可增加生成样本数（>=500）验证稳定性。")
    report_lines.append("- 进入 Step4：prefix continuation leakage。")
    report_lines.append("- 若有资源，可加入 Transformer baseline 做横向对照。")

    (STEP3_ROOT / "STEP3_REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")

    # Save metadata
    meta = {
        "timestamp": datetime.now().isoformat(),
        "project_root": str(PROJECT_ROOT),
        "step2_root": str(STEP2_ROOT),
        "step3_root": str(STEP3_ROOT),
        "experiments": EXPERIMENTS,
        "seed": SEED,
        "protected_clean_count": len(protected_clean_notes_i0),
        "paired_manifest_count": len(protected_rows),
    }
    (STEP3_ROOT / "run_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    log("Step3 pipeline complete")


if __name__ == "__main__":
    main()

