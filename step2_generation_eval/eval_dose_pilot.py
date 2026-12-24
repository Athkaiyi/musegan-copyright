#!/usr/bin/env python3
"""[dose-fix] 评估剂量先导实验。

每个非零剂量模型和同一训练种子的 0% 模型比较，不和 exp_db_p0 比较，
也不把 0% 模型的自相似度 1.0 画进剂量曲线。
"""
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path("/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN")
sys.path.insert(0, str(PROJECT_ROOT / "step2_generation_eval"))
import pipeline_step2_nopandas as step2  # noqa: E402

MANIFEST_PATH = Path(os.environ.get(
    "MUSEGAN_DOSE_MANIFEST",
    str(PROJECT_ROOT / "exp" / "dose_pilot" / "experiment_manifest.json"),
))
OUT_ROOT = Path(os.environ.get(
    "MUSEGAN_DOSE_EVAL_ROOT",
    str(PROJECT_ROOT / "step2_dose_pilot_eval"),
))
MOTIF = "60,62,64,65,67"


def parse_summary(path):
    values = {}
    if not path.exists():
        return values
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if ":" not in line:
                continue
            key, raw = line.split(":", 1)
            values[key.strip()] = raw.strip()
    return values


def generate_one(exp):
    exp_name = exp["exp_name"]
    exp_dir = PROJECT_ROOT / "exp" / "dose_pilot" / exp_name
    out_dir = OUT_ROOT / "generated" / exp_name
    raw_dir = out_dir / "results" / "inference"
    midi_dir = out_dir / "midi"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "generation.log"
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "step2_generation_eval" / "run_inference_seeded.py"),
        "--checkpoint_dir", str(exp_dir / "model"),
        "--result_dir", str(raw_dir),
        "--params", str(exp_dir / "params.yaml"),
        "--config", str(exp_dir / "config.yaml"),
        "--runs", "8",
        "--rows", "5",
        "--columns", "5",
        "--gpu", "0",
    ]
    code = step2.run_cmd(cmd, log_path, extra_env={"MUSEGAN_SEED": "1234"})
    if code != 0:
        return False, midi_dir, 0, "generation exit {0}".format(code)
    npz_dir = raw_dir / "pianorolls" / "fake_x_bernoulli_sampling"
    num_midi, note = step2.split_npz_to_midis(npz_dir, midi_dir)
    if num_midi != 200:
        return False, midi_dir, num_midi, note or "expected 200 midi"
    return True, midi_dir, num_midi, note


def evaluate_pair(ref_dir, gen_dir, out_dir, motif):
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "src" / "evaluation.py"),
        "--ref_dir", str(ref_dir),
        "--gen_dir", str(gen_dir),
        "--output_dir", str(out_dir),
    ]
    if motif:
        cmd.extend(["--motif", motif])
    code = step2.run_cmd(cmd, out_dir / "evaluation.log")
    summary = parse_summary(out_dir / "evaluation_summary.txt")
    return code == 0 and bool(summary), summary


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    experiments = manifest["experiments"]
    by_name = dict((item["exp_name"], item) for item in experiments)
    midi_dirs = {}
    rows = []
    failures = []

    ordered = [item for item in experiments if item["role"] == "anchor"]
    ordered.extend(item for item in experiments if item["role"] != "anchor")

    for exp in ordered:
        print("===== GENERATE {0} {1} =====".format(exp["exp_name"], datetime.now().isoformat()))
        ok, midi_dir, num_midi, note = generate_one(exp)
        midi_dirs[exp["exp_name"]] = midi_dir
        if not ok:
            failures.append(exp["exp_name"] + " generation: " + str(note))
            rows.append({
                "exp_name": exp["exp_name"],
                "include_in_dose_curve": "0",
                "notes": "generation failed: {0}".format(note),
            })
            continue

        anchor_name = exp["anchor"]
        is_self = exp["exp_name"] == anchor_name
        ref_dir = midi_dirs.get(anchor_name)
        if ref_dir is None or not ref_dir.exists():
            failures.append(exp["exp_name"] + " missing anchor " + anchor_name)
            continue
        eval_dir = OUT_ROOT / "evaluation" / exp["exp_name"]
        print("===== EVAL {0} vs {1} =====".format(exp["exp_name"], anchor_name))
        ok_eval, summary = evaluate_pair(ref_dir, midi_dir, eval_dir, MOTIF)
        if not ok_eval:
            failures.append(exp["exp_name"] + " evaluation failed")
        row = {
            "exp_name": exp["exp_name"],
            "role": exp["role"],
            "train_seed": exp["train_seed"],
            "requested_ratio": exp["requested_ratio"],
            "replaced_fraction": exp["replaced_fraction"],
            "num_replaced": exp["num_replaced"],
            "num_phrases": exp["num_phrases"],
            "poisoned_piano_cells": exp["poisoned_piano_cells"],
            "poisoned_cell_rate": exp["poisoned_cell_rate"],
            "notes_per_motif": exp["notes"],
            "repeats": exp["repeats"],
            "note_steps": exp["note_steps"],
            "motif": MOTIF,
            "mode": exp["mode"],
            "anchor": anchor_name,
            "include_in_dose_curve": "0" if is_self else "1",
            "self_reference": "1" if is_self else "0",
            "num_generated": num_midi,
            "reference_midi_dir": str(ref_dir),
            "overall_quality_v2": summary.get("overall_quality_v2", "NA"),
            "overall_quality": summary.get("overall_quality", "NA"),
            "pitch_dtw_similarity": summary.get("pitch_dtw_similarity", "NA"),
            "interval_similarity": summary.get("interval_similarity", "NA"),
            "density_similarity_soft": summary.get("density_similarity_soft", "NA"),
            "density_rel_diff": summary.get("density_rel_diff", "NA"),
            "gen_note_density": summary.get("gen_note_density", "NA"),
            "gen_pitch_entropy": summary.get("gen_pitch_entropy", "NA"),
            "motif_occurrence_rate": summary.get("motif_occurrence_rate", "NA"),
            "data_filename": exp["data_filename"],
            "notes": "self-similarity of the 0% anchor; excluded from the dose curve" if is_self else note or "",
        }
        rows.append(row)
        by_name[exp["exp_name"]] = exp

    fieldnames = [
        "exp_name", "role", "train_seed", "requested_ratio", "replaced_fraction",
        "num_replaced", "num_phrases", "poisoned_piano_cells", "poisoned_cell_rate",
        "notes_per_motif", "repeats", "note_steps", "motif", "mode", "anchor",
        "include_in_dose_curve", "self_reference", "num_generated",
        "reference_midi_dir", "overall_quality_v2", "overall_quality",
        "pitch_dtw_similarity", "interval_similarity", "density_similarity_soft",
        "density_rel_diff", "gen_note_density", "gen_pitch_entropy",
        "motif_occurrence_rate", "data_filename", "notes",
    ]
    csv_path = OUT_ROOT / "dose_pilot_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    fig_dir = OUT_ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    for seed in (0, 1):
        xs = []
        ys = []
        for row in rows:
            if str(row.get("include_in_dose_curve")) != "1":
                continue
            if int(row.get("train_seed", -1)) != seed:
                continue
            try:
                xs.append(float(row["replaced_fraction"]))
                ys.append(float(row["overall_quality_v2"]))
            except (TypeError, ValueError):
                continue
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        plt.plot([xs[i] for i in order], [ys[i] for i in order], marker="o", label="train seed {0}".format(seed))
    plt.xlabel("Replaced phrase fraction")  # [dose-fix]
    plt.ylabel("overall_quality_v2 vs same-seed 0% model")
    plt.title("Dose pilot: fixed 5-note motif")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(str(fig_dir / "dose_pilot_quality_v2.pdf"))
    plt.savefig(str(fig_dir / "dose_pilot_quality_v2.png"), dpi=160)
    plt.close()

    print("wrote {0}".format(csv_path))
    if failures:
        print("FAILURES:")
        for item in failures:
            print(item)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
