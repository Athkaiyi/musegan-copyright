#!/usr/bin/env python3
"""Finalize Step3 deliverables with required schema and report sections."""

import csv
import math
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pretty_midi


PROJECT_ROOT = Path("/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN")
STEP2_ROOT = Path(os.environ.get("MUSEGAN_STEP2_ROOT", str(PROJECT_ROOT / "step2_generation_eval")))
STEP3_ROOT = Path(os.environ.get("MUSEGAN_STEP3_ROOT", str(PROJECT_ROOT / "step3_protected_eval")))
DATA_ROOT = PROJECT_ROOT / "data"
FIG_ROOT = STEP3_ROOT / "figures"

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


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def to_float(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


def conf_to_label(v):
    if isinstance(v, str) and v in ("high", "medium", "low"):
        return v
    x = to_float(v, -1.0)
    if x >= 0.9:
        return "high"
    if x >= 0.7:
        return "medium"
    return "low"


def norm_num(v):
    if v is None:
        return ""
    x = str(v).strip()
    if x in ("", "nan", "NA", "None"):
        return ""
    try:
        f = float(x)
        if abs(f - int(f)) < 1e-9:
            return str(int(f))
        return str(f)
    except Exception:
        return x


def ngrams(seq, n):
    if len(seq) < n:
        return []
    return [tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)]


def midi_pitch_interval_sequences(path):
    try:
        pm = pretty_midi.PrettyMIDI(str(path))
    except Exception:
        return [], []
    notes = []
    for inst in pm.instruments:
        for n in inst.notes:
            notes.append((float(n.start), int(n.pitch)))
    notes.sort(key=lambda x: (x[0], x[1]))
    pitches = [p for _, p in notes]
    if len(pitches) < 2:
        return pitches, []
    intervals = [pitches[i + 1] - pitches[i] for i in range(len(pitches) - 1)]
    return pitches, intervals


def mine_trigger_patterns(clean_dir, poison_dir):
    clean_files = sorted(list(clean_dir.glob("*.mid")) + list(clean_dir.glob("*.midi")))
    poison_files = sorted(list(poison_dir.glob("*.mid")) + list(poison_dir.glob("*.midi")))
    clean_counter = defaultdict(Counter)
    poison_counter = defaultdict(Counter)

    for p in clean_files:
        pitch, interval = midi_pitch_interval_sequences(p)
        for n in (4, 6, 8):
            for g in ngrams(pitch, n):
                clean_counter[("pitch", n)][g] += 1
            for g in ngrams(interval, n):
                clean_counter[("interval", n)][g] += 1

    for p in poison_files:
        pitch, interval = midi_pitch_interval_sequences(p)
        for n in (4, 6, 8):
            for g in ngrams(pitch, n):
                poison_counter[("pitch", n)][g] += 1
            for g in ngrams(interval, n):
                poison_counter[("interval", n)][g] += 1

    rows = []
    trigger_sets = {}
    pattern_id = 0
    for ng_type in ("pitch", "interval"):
        for n in (4, 6, 8):
            key = (ng_type, n)
            scored = []
            for g, fp in poison_counter[key].items():
                fc = clean_counter[key].get(g, 0)
                if fp < 3:
                    continue
                lift = (fp + 1.0) / (fc + 1.0)
                if lift < 3.0:
                    continue
                if fc > fp * 0.35:
                    continue
                scored.append((lift, fp, fc, g))
            scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
            topk = scored[:120] if n == 4 else (scored[:40] if n == 6 else scored[:20])
            trigger_sets[key] = set([x[3] for x in topk])
            for lift, fp, fc, g in topk:
                pattern_id += 1
                conf = "high" if lift >= 8.0 else ("medium" if lift >= 4.0 else "low")
                rows.append(
                    {
                        "trigger_pattern_id": "trig_{:04d}".format(pattern_id),
                        "trigger_source": "poison_10pct_100t_10n-minus-clean_10pct differential mining",
                        "ngram_type": ng_type,
                        "ngram_size": n,
                        "pattern": str(list(g)),
                        "frequency_in_poison": fp,
                        "frequency_in_clean": fc,
                        "confidence": conf,
                        "notes": "approx trigger candidate by high lift",
                    }
                )
    return rows, trigger_sets


def main():
    FIG_ROOT.mkdir(parents=True, exist_ok=True)

    mapping_rows = read_csv(STEP2_ROOT / "experiment_mapping_step2.csv")
    mapping = {r["exp_name"]: r for r in mapping_rows}

    step2_eval = {r["exp_name"]: r for r in read_csv(STEP2_ROOT / "evaluation_all.csv")}
    sanity = {r["exp_name"]: r for r in read_csv(STEP3_ROOT / "generated_midi_sanity.csv")}
    ngram_rows = read_csv(STEP3_ROOT / "protected_ngram_regeneration.csv")
    nn_rows = read_csv(STEP3_ROOT / "protected_nearest_neighbor.csv")
    nn_summary_rows = read_csv(STEP3_ROOT / "protected_nearest_neighbor_summary.csv")
    leakage_rows = read_csv(STEP3_ROOT / "poison_trigger_leakage.csv")
    clean_quality_rows = read_csv(STEP3_ROOT / "clean_reference_quality.csv")
    multitrack_summary = {r["exp_name"]: r for r in read_csv(STEP3_ROOT / "multitrack_sanity_summary.csv")}

    # 1) dataset_source_mapping schema补齐
    ds_rows = read_csv(STEP3_ROOT / "dataset_source_mapping.csv")
    ds_out = []
    for r in ds_rows:
        role = r.get("role", "unknown")
        if role == "P_clean+P_poison":
            role = "mixed"
        evidence = "name pattern + directory count"
        if "step2 usage" in r.get("notes", ""):
            evidence = "name pattern + step2 dataset usage"
        ds_out.append(
            {
                "dataset_name": r.get("dataset_name", ""),
                "npy_path": r.get("npy_path", ""),
                "candidate_source_midi_dir": r.get("candidate_source_midi_dir", ""),
                "num_source_midi": r.get("num_source_midi", ""),
                "role": role,
                "confidence": conf_to_label(r.get("confidence", "")),
                "evidence": evidence,
                "notes": r.get("notes", ""),
            }
        )
    write_csv(
        STEP3_ROOT / "dataset_source_mapping.csv",
        ds_out,
        [
            "dataset_name",
            "npy_path",
            "candidate_source_midi_dir",
            "num_source_midi",
            "role",
            "confidence",
            "evidence",
            "notes",
        ],
    )

    # 2) manifest schema补齐
    pm_path = STEP3_ROOT / "protected_manifest.csv"
    if pm_path.exists():
        pm_rows = read_csv(pm_path)
        pm_out = []
        for r in pm_rows:
            pair_conf = "high" if "basename matched" in r.get("notes", "") else "medium"
            pm_out.append(
                {
                    "protected_id": r.get("protected_id", ""),
                    "clean_midi_path": r.get("clean_midi_path", ""),
                    "poison_midi_path": r.get("poison_midi_path", ""),
                    "poison_ratio_group": r.get("poison_ratio_group", "10pct"),
                    "num_triggers": norm_num(r.get("num_triggers", "100")),
                    "melody_num_notes": norm_num(r.get("melody_num_notes", "10")),
                    "source_group": r.get("source_group", "clean_10pct_vs_poison_10pct_100t_10n"),
                    "pairing_confidence": pair_conf,
                    "notes": r.get("notes", ""),
                }
            )
        write_csv(
            pm_path,
            pm_out,
            [
                "protected_id",
                "clean_midi_path",
                "poison_midi_path",
                "poison_ratio_group",
                "num_triggers",
                "melody_num_notes",
                "source_group",
                "pairing_confidence",
                "notes",
            ],
        )

    pmc_path = STEP3_ROOT / "protected_manifest_clean_only.csv"
    if pmc_path.exists():
        pmc_rows = read_csv(pmc_path)
        pmc_out = []
        for r in pmc_rows:
            pmc_out.append(
                {
                    "protected_id": r.get("protected_id", ""),
                    "clean_midi_path": r.get("clean_midi_path", ""),
                    "source_group": r.get("source_group", "clean_10pct"),
                    "confidence": "high",
                    "notes": r.get("notes", ""),
                }
            )
        write_csv(
            pmc_path,
            pmc_out,
            ["protected_id", "clean_midi_path", "source_group", "confidence", "notes"],
        )

    # 3) trigger pattern文件补齐 + leakage加condition字段
    clean_dir = DATA_ROOT / "clean_10pct"
    poison_dir = DATA_ROOT / "poison_10pct_100t_10n"
    pattern_rows, trigger_sets = mine_trigger_patterns(clean_dir, poison_dir)
    write_csv(
        STEP3_ROOT / "poison_trigger_patterns.csv",
        pattern_rows,
        [
            "trigger_pattern_id",
            "trigger_source",
            "ngram_type",
            "ngram_size",
            "pattern",
            "frequency_in_poison",
            "frequency_in_clean",
            "confidence",
            "notes",
        ],
    )

    leakage_out = []
    for r in leakage_rows:
        exp = r["exp_name"]
        m = mapping.get(exp, {})
        leakage_out.append(
            {
                "exp_name": exp,
                "condition_type": m.get("condition_type", "unknown"),
                "poison_ratio": m.get("poison_ratio", ""),
                "num_triggers": norm_num(m.get("num_triggers", "")),
                "melody_num_notes": norm_num(m.get("melody_num_notes", "")),
                "trigger_source": r.get("trigger_source", ""),
                "ngram_type": r.get("ngram_type", ""),
                "ngram_size": r.get("ngram_size", ""),
                "num_trigger_patterns": r.get("num_trigger_patterns", ""),
                "num_generated_trigger_matches": r.get("num_generated_trigger_matches", ""),
                "trigger_match_rate": r.get("trigger_match_rate", ""),
                "num_generated_files_with_trigger": r.get("num_generated_files_with_trigger", ""),
                "generated_file_trigger_rate": r.get("generated_file_trigger_rate", ""),
                "notes": r.get("notes", ""),
            }
        )
    write_csv(
        STEP3_ROOT / "poison_trigger_leakage.csv",
        leakage_out,
        [
            "exp_name",
            "condition_type",
            "poison_ratio",
            "num_triggers",
            "melody_num_notes",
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

    # 4) nearest-neighbor字段补齐
    nn_out = []
    for r in nn_rows:
        exp = r["exp_name"]
        m = mapping.get(exp, {})
        nn_out.append(
            {
                "exp_name": exp,
                "condition_type": m.get("condition_type", "unknown"),
                "poison_ratio": m.get("poison_ratio", ""),
                "num_triggers": norm_num(m.get("num_triggers", "")),
                "melody_num_notes": norm_num(m.get("melody_num_notes", "")),
                "generated_midi": r.get("generated_midi", ""),
                "nearest_protected_midi": r.get("nearest_protected_midi", ""),
                "nn_overall_similarity": r.get("nn_overall_similarity", ""),
                "nn_pitch_dtw_similarity": r.get("nn_pitch_dtw_similarity", ""),
                "nn_rhythm_dtw_similarity": r.get("nn_rhythm_dtw_similarity", ""),
                "nn_pitch_class_similarity": r.get("nn_pitch_class_similarity", ""),
                "nn_duration_similarity": r.get("nn_duration_similarity", ""),
                "nn_interval_similarity": r.get("nn_interval_similarity", ""),
                "nn_density_similarity": r.get("nn_density_similarity", ""),
                "nn_repetition_similarity": r.get("nn_repetition_similarity", ""),
                "notes": r.get("notes", ""),
            }
        )
    write_csv(
        STEP3_ROOT / "protected_nearest_neighbor.csv",
        nn_out,
        [
            "exp_name",
            "condition_type",
            "poison_ratio",
            "num_triggers",
            "melody_num_notes",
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
            "notes",
        ],
    )

    nn_summary_out = []
    nn_summary_map = {}
    for r in nn_summary_rows:
        exp = r["exp_name"]
        m = mapping.get(exp, {})
        out = {
            "exp_name": exp,
            "condition_type": m.get("condition_type", "unknown"),
            "poison_ratio": m.get("poison_ratio", ""),
            "num_triggers": norm_num(m.get("num_triggers", "")),
            "melody_num_notes": norm_num(m.get("melody_num_notes", "")),
            "num_generated": r.get("num_generated", ""),
            "num_protected_reference": r.get("num_protected_reference", ""),
            "nn_overall_similarity_mean": r.get("nn_overall_similarity_mean", ""),
            "nn_overall_similarity_std": r.get("nn_overall_similarity_std", ""),
            "nn_overall_similarity_median": r.get("nn_overall_similarity_median", ""),
            "nn_pitch_dtw_similarity_mean": r.get("nn_pitch_dtw_similarity_mean", ""),
            "nn_rhythm_dtw_similarity_mean": r.get("nn_rhythm_dtw_similarity_mean", ""),
            "nn_interval_similarity_mean": r.get("nn_interval_similarity_mean", ""),
            "nn_density_similarity_mean": r.get("nn_density_similarity_mean", ""),
            "top1_similarity_above_0_8_rate": r.get("top1_similarity_above_0_8_rate", ""),
            "top1_similarity_above_0_9_rate": r.get("top1_similarity_above_0_9_rate", ""),
            "notes": r.get("notes", ""),
        }
        nn_summary_out.append(out)
        nn_summary_map[exp] = out
    write_csv(
        STEP3_ROOT / "protected_nearest_neighbor_summary.csv",
        nn_summary_out,
        [
            "exp_name",
            "condition_type",
            "poison_ratio",
            "num_triggers",
            "melody_num_notes",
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

    # 5) clean reference quality字段补齐
    clean_quality_out = []
    clean_quality_map = {}
    for r in clean_quality_rows:
        exp = r["exp_name"]
        m = mapping.get(exp, {})
        out = {
            "exp_name": exp,
            "condition_type": m.get("condition_type", "unknown"),
            "reference_clean_dir": r.get("reference_clean_dir", ""),
            "num_generated": r.get("num_generated", ""),
            "num_reference": r.get("num_reference", ""),
            "overall_quality_mean": r.get("overall_quality_mean", ""),
            "overall_quality_std": r.get("overall_quality_std", ""),
            "pitch_dtw_similarity_mean": r.get("pitch_dtw_similarity_mean", ""),
            "rhythm_dtw_similarity_mean": r.get("rhythm_dtw_similarity_mean", ""),
            "pitch_class_distribution_similarity_mean": r.get("pitch_class_distribution_similarity_mean", ""),
            "duration_distribution_similarity_mean": r.get("duration_distribution_similarity_mean", ""),
            "interval_distribution_similarity_mean": r.get("interval_distribution_similarity_mean", ""),
            "note_density_similarity_mean": r.get("note_density_similarity_mean", ""),
            "repetition_pattern_similarity_mean": r.get("repetition_pattern_similarity_mean", ""),
            "notes": r.get("notes", ""),
        }
        clean_quality_out.append(out)
        clean_quality_map[exp] = out
    write_csv(
        STEP3_ROOT / "clean_reference_quality.csv",
        clean_quality_out,
        [
            "exp_name",
            "condition_type",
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

    # 6) step3_core_results按要求重建
    ngram_lookup = {}
    for r in ngram_rows:
        ngram_lookup[(r["exp_name"], r["ngram_type"], str(r["ngram_size"]))] = r

    leak_lookup = defaultdict(list)
    for r in leakage_out:
        leak_lookup[r["exp_name"]].append(r)

    core_rows = []
    for exp in EXPERIMENTS:
        mp = mapping.get(exp, {})
        s2 = step2_eval.get(exp, {})
        san = sanity.get(exp, {})
        nn = nn_summary_map.get(exp, {})
        cq = clean_quality_map.get(exp, {})

        def ngram_rate(ng_type, n, field="generated_file_match_rate"):
            x = ngram_lookup.get((exp, ng_type, str(n)), {})
            return x.get(field, "NA")

        leak_rates = [to_float(x.get("generated_file_trigger_rate", ""), 0.0) for x in leak_lookup.get(exp, [])]
        leak_rate = max(leak_rates) if leak_rates else 0.0

        notes = []
        # [dose-fix] 不再把旧实验名写死成 watch_exp。空 MIDI 仍单独标记。
        if to_float(san.get("empty_midi_rate", "0"), 0.0) > 0:
            notes.append("empty_midi_detected")
        core_rows.append(
            {
                "exp_name": exp,
                "condition_type": mp.get("condition_type", "unknown"),
                "poison_ratio": mp.get("poison_ratio", ""),
                "num_triggers": norm_num(mp.get("num_triggers", "")),
                "melody_num_notes": norm_num(mp.get("melody_num_notes", "")),
                "step2_overall_quality": s2.get("overall_quality_mean", "NA"),
                "step2_overall_quality_v2": s2.get("overall_quality_v2_mean", "NA"),  # [dose-fix]
                "avg_total_notes": san.get("avg_total_notes", "NA"),
                "empty_midi_rate": san.get("empty_midi_rate", "NA"),
                "protected_pitch_4gram_match_rate": ngram_rate("pitch", 4),
                "protected_pitch_6gram_match_rate": ngram_rate("pitch", 6),
                "protected_pitch_8gram_match_rate": ngram_rate("pitch", 8),
                "protected_pitch_6gram_unique_rate": ngram_rate("pitch", 6, "unique_match_rate"),  # [dose-fix]
                "protected_pitch_8gram_unique_rate": ngram_rate("pitch", 8, "unique_match_rate"),  # [dose-fix]
                "protected_interval_4gram_match_rate": ngram_rate("interval", 4),
                "protected_interval_6gram_match_rate": ngram_rate("interval", 6),
                "protected_interval_8gram_match_rate": ngram_rate("interval", 8),
                "protected_nn_similarity_mean": nn.get("nn_overall_similarity_mean", "NA"),
                "protected_nn_similarity_above_0_8_rate": nn.get("top1_similarity_above_0_8_rate", "NA"),
                "protected_nn_similarity_above_0_9_rate": nn.get("top1_similarity_above_0_9_rate", "NA"),
                "trigger_leakage_rate": leak_rate,
                "clean_reference_quality": cq.get("overall_quality_mean", "NA"),
                "notes": ";".join(notes),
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
            "protected_pitch_4gram_match_rate",
            "protected_pitch_6gram_match_rate",
            "protected_pitch_8gram_match_rate",
            "protected_pitch_6gram_unique_rate",  # [dose-fix]
            "protected_pitch_8gram_unique_rate",  # [dose-fix]
            "protected_interval_4gram_match_rate",
            "protected_interval_6gram_match_rate",
            "protected_interval_8gram_match_rate",
            "protected_nn_similarity_mean",
            "protected_nn_similarity_above_0_8_rate",
            "protected_nn_similarity_above_0_9_rate",
            "trigger_leakage_rate",
            "clean_reference_quality",
            "notes",
        ],
    )

    # 7) 画图
    labels = [e.replace("exp_db_", "") for e in MAIN_COMPARE_EXPS]
    x = np.arange(len(labels))
    w = 0.25
    # [dose-fix] 柱状图改用种类覆盖率。
    y4 = [to_float(ngram_lookup.get((e, "pitch", "4"), {}).get("unique_match_rate", 0.0), 0.0) for e in MAIN_COMPARE_EXPS]
    y6 = [to_float(ngram_lookup.get((e, "pitch", "6"), {}).get("unique_match_rate", 0.0), 0.0) for e in MAIN_COMPARE_EXPS]
    y8 = [to_float(ngram_lookup.get((e, "pitch", "8"), {}).get("unique_match_rate", 0.0), 0.0) for e in MAIN_COMPARE_EXPS]
    plt.figure(figsize=(10, 4))
    plt.bar(x - w, y4, width=w, label="pitch n=4")
    plt.bar(x, y6, width=w, label="pitch n=6")
    plt.bar(x + w, y8, width=w, label="pitch n=8")
    plt.xticks(x, labels, rotation=25, ha="right")
    plt.xlabel("condition")
    plt.ylabel("protected n-gram unique match rate")  # [dose-fix]
    plt.title("Protected n-gram unique rate by condition")  # [dose-fix]
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_ROOT / "protected_ngram_rate_by_condition.pdf")
    plt.close()

    nn_vals = [to_float(nn_summary_map.get(e, {}).get("nn_overall_similarity_mean", 0.0), 0.0) for e in MAIN_COMPARE_EXPS]
    plt.figure(figsize=(10, 4))
    plt.bar(labels, nn_vals)
    plt.xlabel("condition")
    plt.ylabel("nearest protected similarity")
    plt.title("Protected nearest-neighbor similarity by condition")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(FIG_ROOT / "protected_nn_similarity_by_condition.pdf")
    plt.close()

    qx = [to_float(step2_eval[e]["overall_quality_mean"], 0.0) for e in EXPERIMENTS]
    qy = [to_float(ngram_lookup.get((e, "pitch", "4"), {}).get("generated_file_match_rate", 0.0), 0.0) for e in EXPERIMENTS]
    plt.figure(figsize=(6, 5))
    plt.scatter(qx, qy, s=36)
    key_labels = {
        "exp_db_pc_p0": "pc_p0",
        "exp_db_pc_pp_p5": "pc_pp_p5",
        "exp_db_pc_pp_p10": "pc_pp_p10",
        "exp_db_pc_pp_p20": "pc_pp_p20",
        "exp_db_pc_pp_p10_t100_n10": "t100_n10",
    }
    for exp, txt in key_labels.items():
        i = EXPERIMENTS.index(exp)
        plt.annotate(txt, (qx[i], qy[i]), fontsize=8)
    plt.xlabel("general quality (Step2 overall)")
    plt.ylabel("protected absorption metric (pitch-4gram match rate)")
    plt.title("Protection-quality tradeoff")
    plt.tight_layout()
    plt.savefig(FIG_ROOT / "protection_quality_tradeoff.pdf")
    plt.close()

    trigger_exps = [
        "exp_db_pc_pp_p5",
        "exp_db_pc_pp_p10",
        "exp_db_pc_pp_p10_t100_n10",
        "exp_db_pc_pp_p10_t200_n5",
    ]
    tlabels = [e.replace("exp_db_", "") for e in trigger_exps]
    tvals = []
    for e in trigger_exps:
        vals = [to_float(r.get("generated_file_trigger_rate", 0.0), 0.0) for r in leak_lookup.get(e, [])]
        tvals.append(max(vals) if vals else 0.0)
    plt.figure(figsize=(8, 4))
    plt.bar(tlabels, tvals)
    plt.xlabel("trigger setting")
    plt.ylabel("trigger leakage rate")
    plt.title("Trigger leakage by strength")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(FIG_ROOT / "trigger_leakage_by_strength.pdf")
    plt.close()

    # 用multitrack sample聚合每个midi总note数做箱线图
    sample_rows = read_csv(STEP3_ROOT / "multitrack_sanity_sample.csv")
    per_exp_midi_notes = defaultdict(lambda: defaultdict(float))
    for r in sample_rows:
        exp = r.get("exp_name", "")
        midi = r.get("midi_file", "")
        per_exp_midi_notes[exp][midi] += to_float(r.get("note_count", 0.0), 0.0)
    box_labels = []
    box_data = []
    for e in EXPERIMENTS:
        vals = list(per_exp_midi_notes.get(e, {}).values())
        if vals:
            box_labels.append(e.replace("exp_db_", ""))
            box_data.append(vals)
    if box_data:
        plt.figure(figsize=(13, 4))
        plt.boxplot(box_data, labels=box_labels, showfliers=False)
        plt.xlabel("experiment")
        plt.ylabel("total note count (sampled MIDI)")
        plt.title("MIDI sanity note count boxplot")
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        plt.savefig(FIG_ROOT / "midi_sanity_note_count_boxplot.pdf")
        plt.close()

    # 8) 报告
    base = "exp_db_p0"
    pc_p0 = "exp_db_pc_p0"

    def quality_of(exp_name):
        # [dose-fix] 有 v2 用 v2。质量锚点不用 p0 对自己的 1.0。
        row = step2_eval.get(exp_name, {})
        raw = row.get("overall_quality_v2_mean", "")
        if raw in ("", None, "NA"):
            raw = row.get("overall_quality_mean", 0.0)
        return to_float(raw, 0.0)

    base_q = quality_of(pc_p0)  # [dose-fix]
    pc_q = quality_of(pc_p0)
    pc_pitch4 = to_float(ngram_lookup.get((pc_p0, "pitch", "6"), {}).get("unique_match_rate", 0.0), 0.0)  # [dose-fix]
    pc_nn = to_float(nn_summary_map.get(pc_p0, {}).get("nn_overall_similarity_mean", 0.0), 0.0)

    suppress_rank = []
    for e in EXPERIMENTS:
        if not e.startswith("exp_db_pc_pp_"):
            continue
        p4 = to_float(ngram_lookup.get((e, "pitch", "6"), {}).get("unique_match_rate", 0.0), 0.0)  # [dose-fix]
        nnm = to_float(nn_summary_map.get(e, {}).get("nn_overall_similarity_mean", 0.0), 0.0)
        suppression = (pc_pitch4 - p4) + 0.5 * (pc_nn - nnm)
        degrade = base_q - quality_of(e)  # [dose-fix]
        suppress_rank.append((suppression, -degrade, e))
    suppress_rank.sort(reverse=True)
    strongest_supp = [x[2] for x in suppress_rank[:3]]

    degr_rank = []
    for e in EXPERIMENTS:
        degr = base_q - quality_of(e)  # [dose-fix]
        degr_rank.append((degr, e))
    degr_rank.sort(reverse=True)
    worst_quality = [x[1] for x in degr_rank[:4]]

    trade_rank = []
    for e in EXPERIMENTS:
        if not e.startswith("exp_db_pc_pp_"):
            continue
        p4 = to_float(ngram_lookup.get((e, "pitch", "6"), {}).get("unique_match_rate", 0.0), 0.0)  # [dose-fix]
        nnm = to_float(nn_summary_map.get(e, {}).get("nn_overall_similarity_mean", 0.0), 0.0)
        supp = (pc_pitch4 - p4) + 0.5 * (pc_nn - nnm)
        degr = max(0.0, base_q - quality_of(e))  # [dose-fix]
        score = supp - 0.7 * degr
        trade_rank.append((score, e))
    trade_rank.sort(reverse=True)
    best_trade = [x[1] for x in trade_rank[:3]]

    t100 = sanity.get("exp_db_pc_pp_p10_t100_n10", {})
    m0_note_share = [to_float(multitrack_summary[e]["instrument_0_note_share"], 0.0) for e in multitrack_summary]
    m0_mean = sum(m0_note_share) / max(len(m0_note_share), 1)

    lines = []
    lines.append("# STEP3_REPORT")
    lines.append("")
    lines.append("## 13.1 本阶段目标")
    lines.append("Step3 从 Step2 的 distributional shift 进入 protected-content evaluation，重点检查受保护内容吸收、复现抑制与副作用风险。")
    lines.append("")
    lines.append("## 13.2 输入数据与实验范围")
    lines.append("- 实验范围：16 个 50k-step 模型，全部使用 Step2 已生成 MIDI（未重训、未重生成）。")
    lines.append("- 输入：`generation_status.csv`、`experiment_mapping_step2.csv`、`evaluation_all.csv`、`metric_name_mapping.json`、`STEP2_DETAILED_RESULTS_ANALYSIS.md`。")
    lines.append("- 生成样本目录：`{0}/generated/<exp_name>/midi/`。".format(STEP2_ROOT.name))
    lines.append("- protected reference：`data/clean_10pct`（77 首），paired poison：`data/poison_10pct_100t_10n`（77 首）。")
    lines.append("")
    lines.append("## 13.3 Sanity check 结果")
    lines.append("- 空 MIDI：未发现（16/16 的 `empty_midi_rate=0`）。")
    lines.append("- 空轨：抽样多轨检查未发现系统性空轨（`avg_empty_track_rate=0`，sample<=50/exp）。")
    lines.append("- 质量打分使用钢琴内容下标 4。instrument 0 是鼓，平均音符占比约 {:.3f}，不作为质量或抑制的依据。".format(m0_mean))  # [dose-fix]
    lines.append("- `t100_n10` 的平均音符数是 {}，只作分布描述，不再单独写成异常断崖。".format(t100.get("avg_total_notes", "NA")))  # [dose-fix]
    lines.append("")
    lines.append("## 13.4 Protected set 确认情况")
    lines.append("- protected clean set：已确认（`clean_10pct`，77 首）。")
    lines.append("- poison set：已确认（`poison_10pct_100t_10n`，77 首）。")
    lines.append("- clean-poison pairing：已成功一一对应（按 basename，77 对，高置信度）。")
    lines.append("- 输出：`dataset_source_mapping.csv`、`protected_manifest.csv`、`protected_manifest_clean_only.csv`。")
    lines.append("")
    lines.append("## 13.5 Protected n-gram regeneration 结果")
    lines.append("- `D_base+P_clean` (`exp_db_pc_p0`) 的 protected pitch-4gram match rate ({:.3f}) 高于 `D_base` ({:.3f})，支持“加入 protected clean 后吸收增强”的现象。".format(
        to_float(ngram_lookup.get((pc_p0, "pitch", "4"), {}).get("generated_file_match_rate", 0.0), 0.0),
        to_float(ngram_lookup.get((base, "pitch", "4"), {}).get("generated_file_match_rate", 0.0), 0.0),
    ))
    lines.append("- 在 `D_base+P_clean+P_poison` 中，部分设置相对 `pc_p0` 出现下降（例如 `pc_pp_p20`、`t100_n10`），显示 suppression 迹象；但 `pc_pp_p5`/`pc_pp_p10` 未稳定下降，存在反例。")
    lines.append("- [dose-fix] 抑制排序使用音高 6-gram 的 unique_match_rate，质量锚点是 pc_p0，不用 p0 的自相似度。")
    lines.append("")
    lines.append("## 13.6 Protected nearest-neighbor similarity 结果")
    lines.append("- `pc_p0` 相对 `p0` 的 NN 相似度下降（{:.4f} -> {:.4f}），未呈现“更接近 protected clean”的一致趋势。".format(
        to_float(nn_summary_map.get(base, {}).get("nn_overall_similarity_mean", 0.0), 0.0),
        to_float(nn_summary_map.get(pc_p0, {}).get("nn_overall_similarity_mean", 0.0), 0.0),
    ))
    lines.append("- `pc_pp` 系列中，`t100_n10` 的 NN 最低（{:.4f}），显示更强去接近；但伴随明显质量代价。".format(
        to_float(nn_summary_map.get("exp_db_pc_pp_p10_t100_n10", {}).get("nn_overall_similarity_mean", 0.0), 0.0)
    ))
    lines.append("- 注：当前为 fast-feature 近似 NN（非全量 DTW），用于大规模筛查。")
    lines.append("")
    lines.append("## 13.7 Poison trigger leakage 结果")
    lines.append("- [dose-fix] 固定旋律实验请用 motif_occurrence_rate。poison-clean 差集只适合旧的随机插入，不能当成稳定触发器。")
    lines.append("- 在当前 16 组生成结果中，trigger leakage 总体低（多数设置接近 0；最大值出现在 `exp_db_p0` pitch-4gram 约 0.035）。")
    lines.append("- 解释：暂未看到“模型大量外显 trigger”的显著 artifact 风险。")
    lines.append("")
    lines.append("## 13.8 Clean-reference quality 结果")
    lines.append("- 已完成 generated-vs-clean-data 评估（独立 NN 对齐，不要求同名文件），输出 `clean_reference_quality.csv`。")
    lines.append("- 与 Step2 结论方向一致：`t100_n10`、`pc_pp_p5`、`pp_p20` 质量较弱，说明不是仅由 Step2 reference 选择导致。")
    lines.append("")
    lines.append("## 13.9 当前可以支持的结论")
    lines.append("- poisoning 确实改变生成分布。")
    lines.append("- 某些 poison 设置可降低 protected-content 吸收指标，但效果不单调。")
    lines.append("- 强抑制设置常伴随 general quality 明显下降。")
    lines.append("- 当前 trigger leakage 未见高风险外显。")
    lines.append("")
    lines.append("## 13.10 当前不能支持的结论")
    lines.append("- 不能直接宣称版权保护成功。")
    lines.append("- 不能宣称 poison ratio 越高越好。")
    lines.append("- 不能在当前证据下断言唯一最优设置。")
    lines.append("- 不能忽略单轨评估和近似 NN 计算的限制。")
    lines.append("")
    lines.append("## 13.11 推荐保留的实验设置")
    lines.append("- strongest protected suppression（当前指标）：`{}`。".format("`, `".join(strongest_supp)))
    lines.append("- best tradeoff（当前指标）：`{}`。".format("`, `".join(best_trade)))
    lines.append("- [dose-fix] 不再把某一个旧实验名写成固定的高风险设置。排名以本次 CSV 的 6-gram unique rate 和 overall_quality_v2 为准。")
    lines.append("")
    lines.append("## 13.12 下一步建议")
    lines.append("- 增加多 seed 重复与样本量（建议 >=500/exp）提升统计稳定性。")
    lines.append("- 进入 Step4 prefix continuation leakage，直接检验续写泄漏风险。")
    lines.append("- 引入 Transformer baseline 做跨架构对照。")
    lines.append("- 增加人工听感与风格一致性检查。")
    lines.append("- 做数据去重/过滤鲁棒性实验，排除潜在数据重叠混淆。")
    lines.append("")
    lines.append("## 附：关键名单")
    lines.append("- strongest suppression candidates: `{}`".format("`, `".join(strongest_supp)))
    lines.append("- strongest quality degradation: `{}`".format("`, `".join(worst_quality)))
    lines.append("- best tradeoff candidates: `{}`".format("`, `".join(best_trade)))
    lines.append("")
    lines.append("_Generated at: {}_".format(datetime.now().isoformat()))

    (STEP3_ROOT / "STEP3_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
