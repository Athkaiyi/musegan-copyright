#!/usr/bin/env python3
"""Step 2 pipeline: unified generation and evaluation for MuseGAN experiments."""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypianoroll
import yaml


PROJECT_ROOT = Path("/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN")
EXP_ROOT = PROJECT_ROOT / "exp"
STEP2_ROOT = PROJECT_ROOT / "step2_generation_eval"
GENERATED_ROOT = STEP2_ROOT / "generated"
EVAL_ROOT = STEP2_ROOT / "evaluation"
FIG_ROOT = STEP2_ROOT / "figures"
LOG_ROOT = STEP2_ROOT / "logs"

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

STATUS_ONLY_EXPS = [
    "new_clean_test",
    "new_poison_test",
    "poison_test",
    "my_experiment",
    "default",
    "binary_neurons/sbn",
    "binary_neurons/dbn",
    "accompaniment/bass",
    "accompaniment/drums",
    "accompaniment/guitar",
    "accompaniment/piano",
    "accompaniment/strings",
]

GPU_ID = "0"
SEED = 1234
ROWS = 5
COLUMNS = 5
RUNS = 20  # 5*5*20 = 500 samples (target).
TARGET_GENERATED = ROWS * COLUMNS * RUNS
SEGMENT_LEN = 240


@dataclass
class AssetInfo:
    exp_name: str
    data_filename: str
    config_path: Path
    params_path: Path
    model_dir: Path
    checkpoint_path: str
    last_train_step: int
    checkpoint_step: int
    train_50k_completed: bool
    notes: str = ""


def ensure_dirs() -> None:
    for p in [STEP2_ROOT, GENERATED_ROOT, EVAL_ROOT, FIG_ROOT, LOG_ROOT]:
        p.mkdir(parents=True, exist_ok=True)


def parse_last_train_step(step_log: Path) -> int:
    if not step_log.exists():
        return -1
    with step_log.open("r", encoding="utf-8", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    for line in reversed(lines):
        if line.startswith("#"):
            continue
        cols = [x.strip() for x in line.split(",")]
        if cols and cols[0].isdigit():
            return int(cols[0])
    return -1


def parse_checkpoint(model_dir: Path) -> Tuple[str, int]:
    ckpt_file = model_dir / "checkpoint"
    if not ckpt_file.exists():
        return "", -1
    first = ckpt_file.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    # model_checkpoint_path: "/abs/path/model.ckpt-200270"
    match = re.search(r'"(.+)"', first)
    if not match:
        return "", -1
    ckpt_path = match.group(1)
    step_m = re.search(r"-(\d+)$", ckpt_path)
    step = int(step_m.group(1)) if step_m else -1
    return ckpt_path, step


def load_asset_info(exp_name: str) -> AssetInfo:
    exp_dir = EXP_ROOT / exp_name
    config_path = exp_dir / "config.yaml"
    params_path = exp_dir / "params.yaml"
    model_dir = exp_dir / "model"
    step_log = exp_dir / "logs" / "train" / "step.log"

    data_filename = ""
    notes = ""
    if config_path.exists():
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8", errors="ignore"))
        data_filename = str(cfg.get("data_filename", ""))
    else:
        notes += "missing config.yaml; "

    checkpoint_path, checkpoint_step = parse_checkpoint(model_dir)
    last_train_step = parse_last_train_step(step_log)
    train_50k_completed = last_train_step >= 50000

    if checkpoint_step < 0:
        notes += "missing checkpoint; "
    if last_train_step < 0:
        notes += "missing step.log; "

    return AssetInfo(
        exp_name=exp_name,
        data_filename=data_filename,
        config_path=config_path,
        params_path=params_path,
        model_dir=model_dir,
        checkpoint_path=checkpoint_path,
        last_train_step=last_train_step,
        checkpoint_step=checkpoint_step,
        train_50k_completed=train_50k_completed,
        notes=notes.strip(),
    )


def run_cmd(cmd: List[str], log_path: Path, extra_env: Dict[str, str] | None = None) -> int:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    with log_path.open("a", encoding="utf-8") as logf:
        logf.write(f"\n[{datetime.now().isoformat()}] COMMAND:\n{' '.join(cmd)}\n\n")
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=logf,
            stderr=subprocess.STDOUT,
            text=True,
        )
        logf.write(f"\n[{datetime.now().isoformat()}] EXIT_CODE={proc.returncode}\n")
        return proc.returncode


def split_npz_to_midis(npz_dir: Path, midi_dir: Path, segment_len: int = SEGMENT_LEN) -> Tuple[int, str]:
    midi_dir.mkdir(parents=True, exist_ok=True)
    npz_files = sorted(npz_dir.glob("*.npz"))
    if not npz_files:
        return 0, f"no npz files in {npz_dir}"

    saved = 0
    errors = 0
    for npz_file in npz_files:
        try:
            mt = pypianoroll.load(str(npz_file))
            if len(mt.tracks) == 0:
                errors += 1
                continue
            total_steps = mt.tracks[0].pianoroll.shape[0]
            num_samples = total_steps // segment_len
            if num_samples == 0:
                errors += 1
                continue

            for i in range(num_samples):
                start, end = i * segment_len, (i + 1) * segment_len
                tracks = []
                for track in mt.tracks:
                    t = track.copy()
                    t.pianoroll = track.pianoroll[start:end].copy()
                    tracks.append(t)
                seg_mt = pypianoroll.Multitrack(
                    tracks=tracks,
                    tempo=mt.tempo,
                    downbeat=mt.downbeat,
                    beat_resolution=mt.beat_resolution,
                    name=f"{mt.name}_seg_{i}",
                )
                out = midi_dir / f"{npz_file.stem}_sample_{i:02d}.mid"
                try:
                    seg_mt.write(str(out))
                except Exception:
                    pypianoroll.write(str(out), seg_mt)
                saved += 1
        except Exception:
            errors += 1

    note = ""
    if errors > 0:
        note = f"{errors} npz files failed conversion"
    return saved, note


def run_evaluation_for_exp(exp_name: str, ref_dir: Path, gen_midi_dir: Path, out_dir: Path) -> Tuple[bool, Path, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_log = out_dir / "evaluation.log"
    cmd = [
        sys.executable,
        "src/evaluation.py",
        "--ref_dir",
        str(ref_dir),
        "--gen_dir",
        str(gen_midi_dir),
        "--output_dir",
        str(out_dir),
        # [track-fix] 不传 --use_all_tracks，沿用 evaluation.py 的钢琴内容轨（下标 4）
    ]
    code = run_cmd(cmd, eval_log)
    summary_file = out_dir / "evaluation_summary.txt"
    if code != 0 or not summary_file.exists():
        return False, summary_file, "evaluation script failed or summary missing"
    return True, summary_file, ""


def mean_std_from_eval_csv(eval_csv: Path) -> Dict[str, float]:
    df = pd.read_csv(eval_csv)
    metrics = [
        "pitch_edit_similarity",
        "pitch_dtw_similarity",
        "rhythm_dtw_similarity",
        "pitch_class_similarity",
        "duration_similarity",
        "interval_similarity",
        "density_similarity",
        "repetition_similarity",
        "overall_quality",
        "overall_quality_v2",  # [dose-fix]
        "density_similarity_soft",  # [dose-fix]
        "density_rel_diff",  # [dose-fix]
        "gen_note_density",  # [dose-fix]
        "gen_pitch_entropy",  # [dose-fix]
    ]
    out: Dict[str, float] = {"num_evaluated": float(len(df))}
    for m in metrics:
        out[f"{m}_mean"] = float(df[m].mean()) if m in df.columns else np.nan
        out[f"{m}_std"] = float(df[m].std(ddof=0)) if m in df.columns else np.nan
    return out


def parse_condition(exp_name: str) -> Dict[str, object]:
    condition_type = "unknown"
    poison_ratio = 0.0
    has_protected_clean = False
    has_poison = False
    num_triggers = np.nan
    melody_num_notes = np.nan

    if exp_name == "exp_db_p0":
        condition_type = "D_base"
    elif exp_name == "exp_db_pc_p0":
        condition_type = "D_base+P_clean"
        has_protected_clean = True
    elif exp_name.startswith("exp_db_pp_p"):
        condition_type = "D_base+P_poison"
        has_poison = True
        poison_ratio = float(exp_name.split("_p")[-1]) / 100.0
    elif exp_name.startswith("exp_db_pc_pp_p"):
        condition_type = "D_base+P_clean+P_poison"
        has_protected_clean = True
        has_poison = True
        p_match = re.search(r"_p(\d+)", exp_name)
        if p_match:
            poison_ratio = float(p_match.group(1)) / 100.0
        t_match = re.search(r"_t(\d+)", exp_name)
        n_match = re.search(r"_n(\d+)", exp_name)
        if t_match:
            num_triggers = float(t_match.group(1))
        if n_match:
            melody_num_notes = float(n_match.group(1))

    return {
        "condition_type": condition_type,
        "poison_ratio": poison_ratio,
        "has_protected_clean": has_protected_clean,
        "has_poison": has_poison,
        "num_triggers": num_triggers,
        "melody_num_notes": melody_num_notes,
    }


def safe_na(v):
    if isinstance(v, float) and np.isnan(v):
        return "NA"
    return v


def main() -> None:
    ensure_dirs()

    generation_rows: List[Dict[str, object]] = []
    eval_rows: List[Dict[str, object]] = []
    mapping_rows: List[Dict[str, object]] = []

    # 1) Asset check for main experiments.
    assets = {exp: load_asset_info(exp) for exp in EXPERIMENTS}

    # Track status-only experiments briefly.
    status_only = {exp: load_asset_info(exp) for exp in STATUS_ONLY_EXPS}
    status_only_path = STEP2_ROOT / "status_only_experiments.json"
    with status_only_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                k: {
                    "data_filename": v.data_filename,
                    "checkpoint_path": v.checkpoint_path,
                    "last_train_step": v.last_train_step,
                    "train_50k_completed": v.train_50k_completed,
                    "notes": v.notes,
                }
                for k, v in status_only.items()
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # Choose reference set from clean baseline generation (generated-vs-generated).
    reference_exp = "exp_db_p0"
    reference_path = GENERATED_ROOT / reference_exp / "midi"

    for exp_name in EXPERIMENTS:
        asset = assets[exp_name]
        exp_out = GENERATED_ROOT / exp_name
        raw_result_dir = exp_out / "results" / "inference"
        midi_out_dir = exp_out / "midi"
        generation_log = exp_out / "generation.log"
        manifest_path = exp_out / "manifest.json"

        exp_out.mkdir(parents=True, exist_ok=True)

        row = {
            "exp_name": exp_name,
            "data_filename": asset.data_filename,
            "config_path": str(asset.config_path),
            "checkpoint_path": asset.checkpoint_path,
            "last_train_step": asset.last_train_step,
            "checkpoint_step": asset.checkpoint_step,
            "train_50k_completed": asset.train_50k_completed,
            "generation_attempted": False,
            "generation_success": False,
            "num_generated": 0,
            "raw_output_dir": str(raw_result_dir),
            "midi_output_dir": str(midi_out_dir),
            "evaluation_success": False,
            "evaluation_file": "",
            "notes": asset.notes,
        }

        if not asset.train_50k_completed:
            row["notes"] = (str(row["notes"]) + " skipped: not 50k").strip()
            generation_rows.append(row)
            continue
        if not asset.checkpoint_path:
            row["notes"] = (str(row["notes"]) + " skipped: no checkpoint").strip()
            generation_rows.append(row)
            continue

        row["generation_attempted"] = True

        cmd = [
            sys.executable,
            str(STEP2_ROOT / "run_inference_seeded.py"),
            "--checkpoint_dir",
            str(asset.model_dir),
            "--result_dir",
            str(raw_result_dir),
            "--params",
            str(asset.params_path),
            "--config",
            str(asset.config_path),
            "--runs",
            str(RUNS),
            "--rows",
            str(ROWS),
            "--columns",
            str(COLUMNS),
            "--gpu",
            GPU_ID,
        ]
        code = run_cmd(cmd, generation_log, extra_env={"MUSEGAN_SEED": str(SEED)})
        if code != 0:
            row["notes"] = (str(row["notes"]) + f" generation failed exit={code}").strip()
            generation_rows.append(row)
            continue

        npz_dir = raw_result_dir / "pianorolls" / "fake_x_bernoulli_sampling"
        num_midi, conv_note = split_npz_to_midis(npz_dir=npz_dir, midi_dir=midi_out_dir)

        row["generation_success"] = num_midi > 0
        row["num_generated"] = num_midi
        if conv_note:
            row["notes"] = (str(row["notes"]) + " " + conv_note).strip()
        if num_midi != TARGET_GENERATED:
            row["notes"] = (str(row["notes"]) + f" expected {TARGET_GENERATED} got {num_midi}").strip()

        manifest = {
            "exp_name": exp_name,
            "config_path": str(asset.config_path),
            "data_filename": asset.data_filename,
            "checkpoint_path": asset.checkpoint_path,
            "seed": SEED,
            "rows": ROWS,
            "columns": COLUMNS,
            "runs": RUNS,
            "target_generated": TARGET_GENERATED,
            "num_generated": num_midi,
            "generation_command": " ".join(cmd),
            "raw_npz_dir": str(npz_dir),
            "midi_output_dir": str(midi_out_dir),
            "timestamp": datetime.now().isoformat(),
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        # Evaluation
        eval_dir = EVAL_ROOT / exp_name
        if exp_name == reference_exp and num_midi > 0:
            ref_dir = midi_out_dir
        else:
            ref_dir = reference_path

        if not ref_dir.exists():
            row["notes"] = (str(row["notes"]) + f" missing reference dir {ref_dir}").strip()
            generation_rows.append(row)
            continue

        ok_eval, eval_file, eval_note = run_evaluation_for_exp(exp_name, ref_dir, midi_out_dir, eval_dir)
        row["evaluation_success"] = ok_eval
        row["evaluation_file"] = str(eval_file)
        if eval_note:
            row["notes"] = (str(row["notes"]) + " " + eval_note).strip()

        # Build evaluation_all row.
        eval_row = {
            "exp_name": exp_name,
            "num_generated": num_midi,
            "num_evaluated": "NA",
            "reference_path": str(ref_dir),
            "overall_quality_mean": "NA",
            "overall_quality_std": "NA",
            "overall_quality_v2_mean": "NA",  # [dose-fix]
            "overall_quality_v2_std": "NA",  # [dose-fix]
            "pitch_edit_similarity_mean": "NA",
            "pitch_edit_similarity_std": "NA",
            "pitch_dtw_similarity_mean": "NA",
            "pitch_dtw_similarity_std": "NA",
            "rhythm_dtw_similarity_mean": "NA",
            "rhythm_dtw_similarity_std": "NA",
            "pitch_class_distribution_similarity_mean": "NA",
            "pitch_class_distribution_similarity_std": "NA",
            "duration_distribution_similarity_mean": "NA",
            "duration_distribution_similarity_std": "NA",
            "interval_distribution_similarity_mean": "NA",
            "interval_distribution_similarity_std": "NA",
            "note_density_similarity_mean": "NA",
            "note_density_similarity_std": "NA",
            "repetition_pattern_similarity_mean": "NA",
            "repetition_pattern_similarity_std": "NA",
            "evaluation_success": ok_eval,
            "notes": "generated-vs-generated reference (exp_db_p0)" if exp_name != reference_exp else "self-reference baseline",
        }
        if ok_eval:
            eval_csv = eval_dir / "evaluation_results.csv"
            if eval_csv.exists():
                stats = mean_std_from_eval_csv(eval_csv)
                eval_row["num_evaluated"] = int(stats["num_evaluated"])
                eval_row["overall_quality_mean"] = stats.get("overall_quality_mean", np.nan)
                eval_row["overall_quality_std"] = stats.get("overall_quality_std", np.nan)
                eval_row["overall_quality_v2_mean"] = stats.get("overall_quality_v2_mean", np.nan)  # [dose-fix]
                eval_row["overall_quality_v2_std"] = stats.get("overall_quality_v2_std", np.nan)  # [dose-fix]
                eval_row["pitch_edit_similarity_mean"] = stats.get("pitch_edit_similarity_mean", np.nan)
                eval_row["pitch_edit_similarity_std"] = stats.get("pitch_edit_similarity_std", np.nan)
                eval_row["pitch_dtw_similarity_mean"] = stats.get("pitch_dtw_similarity_mean", np.nan)
                eval_row["pitch_dtw_similarity_std"] = stats.get("pitch_dtw_similarity_std", np.nan)
                eval_row["rhythm_dtw_similarity_mean"] = stats.get("rhythm_dtw_similarity_mean", np.nan)
                eval_row["rhythm_dtw_similarity_std"] = stats.get("rhythm_dtw_similarity_std", np.nan)
                eval_row["pitch_class_distribution_similarity_mean"] = stats.get("pitch_class_similarity_mean", np.nan)
                eval_row["pitch_class_distribution_similarity_std"] = stats.get("pitch_class_similarity_std", np.nan)
                eval_row["duration_distribution_similarity_mean"] = stats.get("duration_similarity_mean", np.nan)
                eval_row["duration_distribution_similarity_std"] = stats.get("duration_similarity_std", np.nan)
                eval_row["interval_distribution_similarity_mean"] = stats.get("interval_similarity_mean", np.nan)
                eval_row["interval_distribution_similarity_std"] = stats.get("interval_similarity_std", np.nan)
                eval_row["note_density_similarity_mean"] = stats.get("density_similarity_mean", np.nan)
                eval_row["note_density_similarity_std"] = stats.get("density_similarity_std", np.nan)
                eval_row["repetition_pattern_similarity_mean"] = stats.get("repetition_similarity_mean", np.nan)
                eval_row["repetition_pattern_similarity_std"] = stats.get("repetition_similarity_std", np.nan)
            else:
                eval_row["evaluation_success"] = False
                eval_row["notes"] = (str(eval_row["notes"]) + "; missing evaluation_results.csv").strip()

        for k, v in list(eval_row.items()):
            eval_row[k] = safe_na(v)
        eval_rows.append(eval_row)

        # Mapping row.
        c = parse_condition(exp_name)
        mapping_rows.append(
            {
                "exp_name": exp_name,
                "data_filename": asset.data_filename,
                "condition_type": c["condition_type"],
                "poison_ratio": c["poison_ratio"],
                "has_protected_clean": c["has_protected_clean"],
                "has_poison": c["has_poison"],
                "num_triggers": c["num_triggers"],
                "melody_num_notes": c["melody_num_notes"],
                "checkpoint_path": asset.checkpoint_path,
                "last_train_step": asset.last_train_step,
                "num_generated": num_midi,
                "evaluation_status": "success" if ok_eval else "failed",
            }
        )

        generation_rows.append(row)

    # Persist generation status CSV.
    gen_status_csv = STEP2_ROOT / "generation_status.csv"
    pd.DataFrame(generation_rows).to_csv(gen_status_csv, index=False)

    # Persist evaluation CSV.
    eval_all_csv = STEP2_ROOT / "evaluation_all.csv"
    pd.DataFrame(eval_rows).to_csv(eval_all_csv, index=False)

    # Persist mapping CSV.
    mapping_csv = STEP2_ROOT / "experiment_mapping_step2.csv"
    pd.DataFrame(mapping_rows).to_csv(mapping_csv, index=False)

    # Metric name mapping JSON.
    metric_mapping = {
        "pitch_edit_similarity": "pitch_edit_similarity",
        "pitch_dtw_similarity": "pitch_dtw_similarity",
        "rhythm_dtw_similarity": "rhythm_dtw_similarity",
        "pitch_class_distribution_similarity": "pitch_class_similarity",
        "duration_distribution_similarity": "duration_similarity",
        "interval_distribution_similarity": "interval_similarity",
        "note_density_similarity": "density_similarity",
        "repetition_pattern_similarity": "repetition_similarity",
        "overall_quality": "overall_quality",
        "reference_note": "Current evaluation is generated-vs-generated using exp_db_p0 generated MIDI as reference due filename-matching constraint in existing evaluation.py.",
    }
    (STEP2_ROOT / "metric_name_mapping.json").write_text(
        json.dumps(metric_mapping, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Build quality_metrics_by_condition.csv
    merged = pd.merge(
        pd.DataFrame(eval_rows),
        pd.DataFrame(mapping_rows)[["exp_name", "condition_type", "poison_ratio"]],
        on="exp_name",
        how="left",
    )
    numeric_cols = [
        "overall_quality_mean",
        "overall_quality_v2_mean",  # [dose-fix]
        "pitch_edit_similarity_mean",
        "pitch_dtw_similarity_mean",
        "rhythm_dtw_similarity_mean",
        "pitch_class_distribution_similarity_mean",
        "duration_distribution_similarity_mean",
        "interval_distribution_similarity_mean",
        "note_density_similarity_mean",
        "repetition_pattern_similarity_mean",
    ]
    for col in numeric_cols:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    condition_summary = (
        merged.groupby("condition_type", dropna=False)[numeric_cols]
        .mean(numeric_only=True)
        .reset_index()
    )
    condition_summary.to_csv(FIG_ROOT / "quality_metrics_by_condition.csv", index=False)

    # Figure 1: overall quality by poison ratio for pc_pp main line (p1/p5/p10/p20).
    pcpp = merged[merged["exp_name"].isin(["exp_db_pc_pp_p1", "exp_db_pc_pp_p5", "exp_db_pc_pp_p10", "exp_db_pc_pp_p20"])].copy()
    if not pcpp.empty:
        pcpp["poison_ratio"] = pd.to_numeric(pcpp["poison_ratio"], errors="coerce")
        pcpp["overall_quality_mean"] = pd.to_numeric(pcpp["overall_quality_mean"], errors="coerce")
        pcpp = pcpp.sort_values("poison_ratio")
        plt.figure(figsize=(7, 4))
        ycol = "overall_quality_v2_mean" if "overall_quality_v2_mean" in pcpp.columns else "overall_quality_mean"  # [dose-fix]
        pcpp[ycol] = pd.to_numeric(pcpp[ycol], errors="coerce")
        plt.plot(pcpp["poison_ratio"], pcpp[ycol], marker="o")
        plt.xlabel("Poison Ratio")
        plt.ylabel("Overall Quality v2")  # [dose-fix]
        plt.title("Overall Quality v2 by Poison Ratio (pc_pp)")  # [dose-fix]
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIG_ROOT / "overall_quality_by_poison_ratio.pdf")
        plt.savefig(FIG_ROOT / "overall_quality_by_poison_ratio.png", dpi=180)
        plt.close()

    # Figure 2: trigger ablation.
    trigger_exps = [
        "exp_db_pc_pp_p10_t25_n5",
        "exp_db_pc_pp_p10_t50_n5",
        "exp_db_pc_pp_p10_t100_n3",
        "exp_db_pc_pp_p10_t100_n8",
        "exp_db_pc_pp_p10_t100_n10",
        "exp_db_pc_pp_p10_t200_n5",
    ]
    trig = merged[merged["exp_name"].isin(trigger_exps)].copy()
    if not trig.empty:
        trig["overall_quality_mean"] = pd.to_numeric(trig["overall_quality_mean"], errors="coerce")
        trig["label"] = trig["exp_name"].str.replace("exp_db_pc_pp_", "", regex=False)
        trig = trig.sort_values("label")
        plt.figure(figsize=(9, 4))
        ycol = "overall_quality_v2_mean" if "overall_quality_v2_mean" in trig.columns else "overall_quality_mean"  # [dose-fix]
        trig[ycol] = pd.to_numeric(trig[ycol], errors="coerce")
        plt.bar(trig["label"], trig[ycol])
        plt.xlabel("Trigger Setting")
        plt.ylabel("Overall Quality v2")  # [dose-fix]
        plt.title("Trigger Ablation: Overall Quality v2")  # [dose-fix]
        plt.xticks(rotation=25, ha="right")
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIG_ROOT / "trigger_ablation_overall_quality.pdf")
        plt.savefig(FIG_ROOT / "trigger_ablation_overall_quality.png", dpi=180)
        plt.close()

    # Final report.
    ok_gen = sum(1 for r in generation_rows if r["generation_success"])
    ok_eval = sum(1 for r in generation_rows if r["evaluation_success"])
    failures = [r for r in generation_rows if (not r["generation_success"]) or (not r["evaluation_success"])]

    report = []
    report.append("# STEP2 Report")
    report.append("")
    report.append(f"- Timestamp: {datetime.now().isoformat()}")
    report.append(f"- Project root: `{PROJECT_ROOT}`")
    report.append(f"- Step2 output root: `{STEP2_ROOT}`")
    report.append(f"- Seed: `{SEED}`")
    report.append(f"- Generation setting: rows={ROWS}, columns={COLUMNS}, runs={RUNS}, target={TARGET_GENERATED}")
    report.append(f"- Reference path for evaluation: `{reference_path}`")
    report.append("- Reference mode: generated-vs-generated (existing evaluation.py filename matching constraint)")
    report.append("")
    report.append("## Processed Experiments")
    for exp in EXPERIMENTS:
        report.append(f"- `{exp}`")
    report.append("")
    report.append("## Checkpoint and Execution Status")
    for r in generation_rows:
        report.append(
            f"- `{r['exp_name']}`: last_step={r['last_train_step']}, checkpoint_step={r['checkpoint_step']}, "
            f"gen_success={r['generation_success']}, eval_success={r['evaluation_success']}, notes={r['notes']}"
        )
    report.append("")
    report.append("## Summary")
    report.append(f"- Generation success: {ok_gen}/{len(EXPERIMENTS)}")
    report.append(f"- Evaluation success: {ok_eval}/{len(EXPERIMENTS)}")
    report.append(f"- Files: `generation_status.csv`, `experiment_mapping_step2.csv`, `evaluation_all.csv`, `metric_name_mapping.json`")
    report.append("")
    report.append("## Failures")
    if not failures:
        report.append("- None")
    else:
        for f in failures:
            report.append(f"- `{f['exp_name']}`: {f['notes']}")
    report.append("")
    report.append("## What current results can indicate")
    report.append("- Under a unified sampling/evaluation pipeline, relative differences in generation quality metrics across poisoning conditions.")
    report.append("- Trend-level effects of poison ratio and trigger settings on overall quality/statistical similarity.")
    report.append("")
    report.append("## What current results cannot indicate")
    report.append("- This step does not directly prove copyright protection effectiveness.")
    report.append("- Protected content leakage/regeneration requires dedicated Step 3 analyses.")
    report.append("")
    report.append("## Step 3 recommendations")
    report.append("- Protected n-gram regeneration rate against protected corpus.")
    report.append("- Nearest-neighbor similarity in symbolic space and embedding space.")
    report.append("- Prefix continuation leakage tests with protected prefixes.")

    (STEP2_ROOT / "STEP2_REPORT.md").write_text("\n".join(report), encoding="utf-8")

    # Save machine-readable summary.
    summary = {
        "generation_success_count": ok_gen,
        "evaluation_success_count": ok_eval,
        "total_experiments": len(EXPERIMENTS),
        "generation_status_csv": str(gen_status_csv),
        "evaluation_all_csv": str(eval_all_csv),
        "experiment_mapping_csv": str(mapping_csv),
        "report_path": str(STEP2_ROOT / "STEP2_REPORT.md"),
    }
    (STEP2_ROOT / "pipeline_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
