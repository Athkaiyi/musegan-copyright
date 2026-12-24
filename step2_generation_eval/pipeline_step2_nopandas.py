#!/usr/bin/env python3
"""Step 2 pipeline without pandas (Python 3.6 compatible)."""

import csv
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pypianoroll
import yaml


PROJECT_ROOT = Path("/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN")
# [track-fix] 允许把同一套 16 组实验指到新目录，避免覆盖原 step2 结果。
EXP_ROOT = Path(os.environ.get("MUSEGAN_EXP_ROOT", str(PROJECT_ROOT / "exp")))
STEP2_ROOT = Path(os.environ.get("MUSEGAN_STEP2_ROOT", str(PROJECT_ROOT / "step2_generation_eval")))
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
RUNS = 8
TARGET_GENERATED = ROWS * COLUMNS * RUNS
SEGMENT_LEN = 240


def ensure_dirs():
    for p in [STEP2_ROOT, GENERATED_ROOT, EVAL_ROOT, FIG_ROOT, LOG_ROOT]:
        p.mkdir(parents=True, exist_ok=True)


def parse_last_train_step(step_log):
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


def parse_checkpoint(model_dir):
    ckpt_file = model_dir / "checkpoint"
    if not ckpt_file.exists():
        return "", -1
    first_line = ckpt_file.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    match = re.search(r'"(.+)"', first_line)
    if not match:
        return "", -1
    ckpt_path = match.group(1)
    step_match = re.search(r"-(\d+)$", ckpt_path)
    step = int(step_match.group(1)) if step_match else -1
    return ckpt_path, step


def load_asset_info(exp_name):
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
    if checkpoint_step < 0:
        notes += "missing checkpoint; "
    if last_train_step < 0:
        notes += "missing step.log; "
    return {
        "exp_name": exp_name,
        "data_filename": data_filename,
        "config_path": config_path,
        "params_path": params_path,
        "model_dir": model_dir,
        "checkpoint_path": checkpoint_path,
        "last_train_step": last_train_step,
        "checkpoint_step": checkpoint_step,
        "train_50k_completed": last_train_step >= 50000,
        "notes": notes.strip(),
    }


def run_cmd(cmd, log_path, extra_env=None):
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    with log_path.open("a", encoding="utf-8") as logf:
        logf.write("\n[{0}] COMMAND:\n{1}\n\n".format(datetime.now().isoformat(), " ".join(cmd)))
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=logf,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
        )
        logf.write("\n[{0}] EXIT_CODE={1}\n".format(datetime.now().isoformat(), proc.returncode))
        return proc.returncode


def split_npz_to_midis(npz_dir, midi_dir, segment_len=SEGMENT_LEN):
    npz_dir = Path(npz_dir)
    midi_dir = Path(midi_dir)
    midi_dir.mkdir(parents=True, exist_ok=True)
    npz_files = sorted(npz_dir.glob("*.npz"))
    if not npz_files:
        return 0, "no npz files in {0}".format(npz_dir)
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
                start = i * segment_len
                end = (i + 1) * segment_len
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
                    name="{0}_seg_{1}".format(mt.name, i),
                )
                out_path = midi_dir / "{0}_sample_{1:02d}.mid".format(npz_file.stem, i)
                try:
                    seg_mt.write(str(out_path))
                except Exception:
                    pypianoroll.write(str(out_path), seg_mt)
                saved += 1
        except Exception:
            errors += 1
    note = ""
    if errors > 0:
        note = "{0} npz files failed conversion".format(errors)
    return saved, note


def run_evaluation_for_exp(ref_dir, gen_midi_dir, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "evaluation.log"
    cmd = [
        sys.executable,
        "src/evaluation.py",
        "--ref_dir",
        str(ref_dir),
        "--gen_dir",
        str(gen_midi_dir),
        "--output_dir",
        str(out_dir),
    ]
    code = run_cmd(cmd, log_path)
    summary_file = out_dir / "evaluation_summary.txt"
    if code != 0 or not summary_file.exists():
        return False, summary_file, "evaluation script failed or summary missing"
    return True, summary_file, ""


def mean_std_from_eval_csv(eval_csv):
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
    values = dict((m, []) for m in metrics)
    count = 0
    with eval_csv.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            count += 1
            for m in metrics:
                try:
                    values[m].append(float(row[m]))
                except Exception:
                    pass
    out = {"num_evaluated": count}
    for m in metrics:
        arr = np.array(values[m], dtype=np.float32)
        if arr.size == 0:
            out[m + "_mean"] = np.nan
            out[m + "_std"] = np.nan
        else:
            out[m + "_mean"] = float(np.mean(arr))
            out[m + "_std"] = float(np.std(arr))
    return out


def parse_condition(exp_name):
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


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    ensure_dirs()
    generation_rows = []
    eval_rows = []
    mapping_rows = []
    eval_rows_by_exp = {}

    assets = dict((exp, load_asset_info(exp)) for exp in EXPERIMENTS)
    status_only = dict((exp, load_asset_info(exp)) for exp in STATUS_ONLY_EXPS)
    (STEP2_ROOT / "status_only_experiments.json").write_text(
        json.dumps(status_only, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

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
            "data_filename": asset["data_filename"],
            "config_path": str(asset["config_path"]),
            "checkpoint_path": asset["checkpoint_path"],
            "last_train_step": asset["last_train_step"],
            "checkpoint_step": asset["checkpoint_step"],
            "train_50k_completed": asset["train_50k_completed"],
            "generation_attempted": False,
            "generation_success": False,
            "num_generated": 0,
            "raw_output_dir": str(raw_result_dir),
            "midi_output_dir": str(midi_out_dir),
            "evaluation_success": False,
            "evaluation_file": "",
            "notes": asset["notes"],
        }

        if not asset["train_50k_completed"]:
            row["notes"] = (str(row["notes"]) + " skipped: not 50k").strip()
            generation_rows.append(row)
            continue
        if not asset["checkpoint_path"]:
            row["notes"] = (str(row["notes"]) + " skipped: no checkpoint").strip()
            generation_rows.append(row)
            continue

        row["generation_attempted"] = True
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "step2_generation_eval" / "run_inference_seeded.py"),
            "--checkpoint_dir",
            str(asset["model_dir"]),
            "--result_dir",
            str(raw_result_dir),
            "--params",
            str(asset["params_path"]),
            "--config",
            str(asset["config_path"]),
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
            row["notes"] = (str(row["notes"]) + " generation failed exit={0}".format(code)).strip()
            generation_rows.append(row)
            continue

        npz_dir = raw_result_dir / "pianorolls" / "fake_x_bernoulli_sampling"
        num_midi, conv_note = split_npz_to_midis(npz_dir=npz_dir, midi_dir=midi_out_dir)
        row["generation_success"] = num_midi > 0
        row["num_generated"] = num_midi
        if conv_note:
            row["notes"] = (str(row["notes"]) + " " + conv_note).strip()
        if num_midi != TARGET_GENERATED:
            row["notes"] = (str(row["notes"]) + " expected {0} got {1}".format(TARGET_GENERATED, num_midi)).strip()

        manifest = {
            "exp_name": exp_name,
            "config_path": str(asset["config_path"]),
            "data_filename": asset["data_filename"],
            "checkpoint_path": asset["checkpoint_path"],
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

        eval_dir = EVAL_ROOT / exp_name
        ref_dir = midi_out_dir if exp_name == reference_exp else reference_path
        if not ref_dir.exists():
            row["notes"] = (str(row["notes"]) + " missing reference dir {0}".format(ref_dir)).strip()
            generation_rows.append(row)
            continue

        ok_eval, eval_file, eval_note = run_evaluation_for_exp(ref_dir, midi_out_dir, eval_dir)
        row["evaluation_success"] = ok_eval
        row["evaluation_file"] = str(eval_file)
        if eval_note:
            row["notes"] = (str(row["notes"]) + " " + eval_note).strip()

        eval_row = {
            "exp_name": exp_name,
            "num_generated": num_midi,
            "num_evaluated": "NA",
            "reference_path": str(ref_dir),
            "overall_quality_mean": "NA",
            "overall_quality_std": "NA",
            "overall_quality_v2_mean": "NA",  # [dose-fix]
            "overall_quality_v2_std": "NA",  # [dose-fix]
            "density_similarity_soft_mean": "NA",  # [dose-fix]
            "density_rel_diff_mean": "NA",  # [dose-fix]
            "gen_note_density_mean": "NA",  # [dose-fix]
            "gen_pitch_entropy_mean": "NA",  # [dose-fix]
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
            "notes": "generated-vs-generated reference (exp_db_p0); single-track eval (instrument_idx=4 piano)" if exp_name != reference_exp else "self-reference baseline; single-track eval (instrument_idx=4 piano)",
        }

        if ok_eval:
            eval_csv = eval_dir / "evaluation_results.csv"
            if eval_csv.exists():
                stats = mean_std_from_eval_csv(eval_csv)
                eval_row["num_evaluated"] = stats["num_evaluated"]
                eval_row["overall_quality_mean"] = stats["overall_quality_mean"]
                eval_row["overall_quality_std"] = stats["overall_quality_std"]
                eval_row["pitch_edit_similarity_mean"] = stats["pitch_edit_similarity_mean"]
                eval_row["pitch_edit_similarity_std"] = stats["pitch_edit_similarity_std"]
                eval_row["pitch_dtw_similarity_mean"] = stats["pitch_dtw_similarity_mean"]
                eval_row["pitch_dtw_similarity_std"] = stats["pitch_dtw_similarity_std"]
                eval_row["rhythm_dtw_similarity_mean"] = stats["rhythm_dtw_similarity_mean"]
                eval_row["rhythm_dtw_similarity_std"] = stats["rhythm_dtw_similarity_std"]
                eval_row["pitch_class_distribution_similarity_mean"] = stats["pitch_class_similarity_mean"]
                eval_row["pitch_class_distribution_similarity_std"] = stats["pitch_class_similarity_std"]
                eval_row["duration_distribution_similarity_mean"] = stats["duration_similarity_mean"]
                eval_row["duration_distribution_similarity_std"] = stats["duration_similarity_std"]
                eval_row["interval_distribution_similarity_mean"] = stats["interval_similarity_mean"]
                eval_row["interval_distribution_similarity_std"] = stats["interval_similarity_std"]
                eval_row["note_density_similarity_mean"] = stats["density_similarity_mean"]
                eval_row["note_density_similarity_std"] = stats["density_similarity_std"]
                eval_row["repetition_pattern_similarity_mean"] = stats["repetition_similarity_mean"]
                eval_row["repetition_pattern_similarity_std"] = stats["repetition_similarity_std"]
                # [dose-fix] 剂量曲线读 v2。旧 CSV 没有这些列时保持 NA。
                for key in (
                    "overall_quality_v2",
                    "density_similarity_soft",
                    "density_rel_diff",
                    "gen_note_density",
                    "gen_pitch_entropy",
                ):
                    if key + "_mean" in stats:
                        eval_row[key + "_mean"] = stats[key + "_mean"]
                    if key + "_std" in stats:
                        eval_row[key + "_std"] = stats[key + "_std"]
            else:
                eval_row["evaluation_success"] = False
                eval_row["notes"] = (str(eval_row["notes"]) + "; missing evaluation_results.csv").strip()

        eval_rows.append(eval_row)
        eval_rows_by_exp[exp_name] = eval_row

        cond = parse_condition(exp_name)
        mapping_rows.append(
            {
                "exp_name": exp_name,
                "data_filename": asset["data_filename"],
                "condition_type": cond["condition_type"],
                "poison_ratio": cond["poison_ratio"],
                "has_protected_clean": cond["has_protected_clean"],
                "has_poison": cond["has_poison"],
                "num_triggers": cond["num_triggers"],
                "melody_num_notes": cond["melody_num_notes"],
                "checkpoint_path": asset["checkpoint_path"],
                "last_train_step": asset["last_train_step"],
                "num_generated": num_midi,
                "evaluation_status": "success" if ok_eval else "failed",
            }
        )

        generation_rows.append(row)

    generation_fields = [
        "exp_name",
        "data_filename",
        "config_path",
        "checkpoint_path",
        "last_train_step",
        "checkpoint_step",
        "train_50k_completed",
        "generation_attempted",
        "generation_success",
        "num_generated",
        "raw_output_dir",
        "midi_output_dir",
        "evaluation_success",
        "evaluation_file",
        "notes",
    ]
    write_csv(STEP2_ROOT / "generation_status.csv", generation_rows, generation_fields)

    eval_fields = [
        "exp_name",
        "num_generated",
        "num_evaluated",
        "reference_path",
        "overall_quality_mean",
        "overall_quality_std",
        "overall_quality_v2_mean",  # [dose-fix]
        "overall_quality_v2_std",  # [dose-fix]
        "density_similarity_soft_mean",  # [dose-fix]
        "density_rel_diff_mean",  # [dose-fix]
        "gen_note_density_mean",  # [dose-fix]
        "gen_pitch_entropy_mean",  # [dose-fix]
        "pitch_edit_similarity_mean",
        "pitch_edit_similarity_std",
        "pitch_dtw_similarity_mean",
        "pitch_dtw_similarity_std",
        "rhythm_dtw_similarity_mean",
        "rhythm_dtw_similarity_std",
        "pitch_class_distribution_similarity_mean",
        "pitch_class_distribution_similarity_std",
        "duration_distribution_similarity_mean",
        "duration_distribution_similarity_std",
        "interval_distribution_similarity_mean",
        "interval_distribution_similarity_std",
        "note_density_similarity_mean",
        "note_density_similarity_std",
        "repetition_pattern_similarity_mean",
        "repetition_pattern_similarity_std",
        "evaluation_success",
        "notes",
    ]
    write_csv(STEP2_ROOT / "evaluation_all.csv", eval_rows, eval_fields)

    mapping_fields = [
        "exp_name",
        "data_filename",
        "condition_type",
        "poison_ratio",
        "has_protected_clean",
        "has_poison",
        "num_triggers",
        "melody_num_notes",
        "checkpoint_path",
        "last_train_step",
        "num_generated",
        "evaluation_status",
    ]
    write_csv(STEP2_ROOT / "experiment_mapping_step2.csv", mapping_rows, mapping_fields)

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
        "overall_quality_v2": "overall_quality_v2",  # [dose-fix]
        "reference_note": "Current evaluation is generated-vs-generated using exp_db_p0 generated MIDI as reference due filename-matching constraint in existing evaluation.py. Evaluation runs with default instrument_idx=4 (piano-content track).",
    }
    (STEP2_ROOT / "metric_name_mapping.json").write_text(
        json.dumps(metric_mapping, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # quality_metrics_by_condition.csv
    metrics = [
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
    cond_stats = defaultdict(lambda: defaultdict(list))
    for m in mapping_rows:
        exp = m["exp_name"]
        cond = m["condition_type"]
        if exp not in eval_rows_by_exp:
            continue
        e = eval_rows_by_exp[exp]
        for metric in metrics:
            try:
                val = float(e[metric])
            except Exception:
                continue
            if np.isnan(val):
                continue
            cond_stats[cond][metric].append(val)

    quality_rows = []
    for cond, mvals in cond_stats.items():
        row = {"condition_type": cond}
        for metric in metrics:
            vals = mvals.get(metric, [])
            row[metric] = float(np.mean(vals)) if vals else "NA"
        quality_rows.append(row)
    write_csv(FIG_ROOT / "quality_metrics_by_condition.csv", quality_rows, ["condition_type"] + metrics)

    # Figure: overall_quality_by_poison_ratio
    pcpp_exps = ["exp_db_pc_pp_p1", "exp_db_pc_pp_p5", "exp_db_pc_pp_p10", "exp_db_pc_pp_p20"]
    x_vals = []
    y_vals = []
    for exp in pcpp_exps:
        if exp not in eval_rows_by_exp:
            continue
        row = eval_rows_by_exp[exp]
        p = float(exp.split("_p")[-1]) / 100.0
        try:
            # [dose-fix] 图使用不封顶密度的 v2。没有 v2 时才退回旧总分。
            raw_y = row.get("overall_quality_v2_mean", "NA")
            if raw_y in ("NA", None, ""):
                raw_y = row["overall_quality_mean"]
            y = float(raw_y)
        except Exception:
            continue
        if np.isnan(y):
            continue
        x_vals.append(p)
        y_vals.append(y)
    if x_vals:
        order = np.argsort(np.array(x_vals))
        xs = np.array(x_vals)[order]
        ys = np.array(y_vals)[order]
        plt.figure(figsize=(7, 4))
        plt.plot(xs, ys, marker="o")
        plt.xlabel("Poison Ratio")
        plt.ylabel("Overall Quality v2")  # [dose-fix]
        plt.title("Overall Quality v2 by Poison Ratio (pc_pp)")  # [dose-fix]
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIG_ROOT / "overall_quality_by_poison_ratio.pdf")
        plt.savefig(FIG_ROOT / "overall_quality_by_poison_ratio.png", dpi=180)
        plt.close()

    # Figure: trigger_ablation_overall_quality
    trigger_exps = [
        "exp_db_pc_pp_p10_t25_n5",
        "exp_db_pc_pp_p10_t50_n5",
        "exp_db_pc_pp_p10_t100_n3",
        "exp_db_pc_pp_p10_t100_n8",
        "exp_db_pc_pp_p10_t100_n10",
        "exp_db_pc_pp_p10_t200_n5",
    ]
    labels = []
    vals = []
    for exp in trigger_exps:
        if exp not in eval_rows_by_exp:
            continue
        row = eval_rows_by_exp[exp]
        try:
            raw_y = row.get("overall_quality_v2_mean", "NA")  # [dose-fix]
            if raw_y in ("NA", None, ""):
                raw_y = row["overall_quality_mean"]
            y = float(raw_y)
        except Exception:
            continue
        if np.isnan(y):
            continue
        labels.append(exp.replace("exp_db_pc_pp_", ""))
        vals.append(y)
    if labels:
        plt.figure(figsize=(9, 4))
        plt.bar(labels, vals)
        plt.xlabel("Trigger Setting")
        plt.ylabel("Overall Quality v2")  # [dose-fix]
        plt.title("Trigger Ablation: Overall Quality v2")  # [dose-fix]
        plt.xticks(rotation=25, ha="right")
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIG_ROOT / "trigger_ablation_overall_quality.pdf")
        plt.savefig(FIG_ROOT / "trigger_ablation_overall_quality.png", dpi=180)
        plt.close()

    ok_gen = sum(1 for r in generation_rows if r["generation_success"])
    ok_eval = sum(1 for r in generation_rows if r["evaluation_success"])
    failures = [r for r in generation_rows if (not r["generation_success"]) or (not r["evaluation_success"])]

    report_lines = []
    report_lines.append("# STEP2 Report")
    report_lines.append("")
    report_lines.append("- Timestamp: {0}".format(datetime.now().isoformat()))
    report_lines.append("- Project root: `{0}`".format(PROJECT_ROOT))
    report_lines.append("- Step2 output root: `{0}`".format(STEP2_ROOT))
    report_lines.append("- Seed: `{0}`".format(SEED))
    report_lines.append("- Generation setting: rows={0}, columns={1}, runs={2}, target={3}".format(ROWS, COLUMNS, RUNS, TARGET_GENERATED))
    report_lines.append("- Reference path for evaluation: `{0}`".format(reference_path))
    report_lines.append("- Reference mode: generated-vs-generated (existing evaluation.py filename matching constraint)")
    report_lines.append("- Evaluation mode: single-track (instrument_idx=4 piano content), not use_all_tracks")
    report_lines.append("")
    report_lines.append("## Processed Experiments")
    for exp in EXPERIMENTS:
        report_lines.append("- `{0}`".format(exp))
    report_lines.append("")
    report_lines.append("## Checkpoint and Execution Status")
    for r in generation_rows:
        report_lines.append(
            "- `{0}`: last_step={1}, checkpoint_step={2}, gen_success={3}, eval_success={4}, notes={5}".format(
                r["exp_name"], r["last_train_step"], r["checkpoint_step"], r["generation_success"], r["evaluation_success"], r["notes"]
            )
        )
    report_lines.append("")
    report_lines.append("## Summary")
    report_lines.append("- Generation success: {0}/{1}".format(ok_gen, len(EXPERIMENTS)))
    report_lines.append("- Evaluation success: {0}/{1}".format(ok_eval, len(EXPERIMENTS)))
    report_lines.append("- Files: `generation_status.csv`, `experiment_mapping_step2.csv`, `evaluation_all.csv`, `metric_name_mapping.json`")
    report_lines.append("")
    report_lines.append("## Failures")
    if not failures:
        report_lines.append("- None")
    else:
        for f in failures:
            report_lines.append("- `{0}`: {1}".format(f["exp_name"], f["notes"]))
    report_lines.append("")
    report_lines.append("## What current results can indicate")
    report_lines.append("- Under a unified sampling/evaluation pipeline, relative differences in generation quality metrics across poisoning conditions.")
    report_lines.append("- Trend-level effects of poison ratio and trigger settings on overall quality/statistical similarity.")
    report_lines.append("")
    report_lines.append("## What current results cannot indicate")
    report_lines.append("- This step does not directly prove copyright protection effectiveness.")
    report_lines.append("- Protected content leakage/regeneration requires dedicated Step 3 analyses.")
    report_lines.append("")
    report_lines.append("## Step 3 recommendations")
    report_lines.append("- Protected n-gram regeneration rate against protected corpus.")
    report_lines.append("- Nearest-neighbor similarity in symbolic space and embedding space.")
    report_lines.append("- Prefix continuation leakage tests with protected prefixes.")

    report_path = STEP2_ROOT / "STEP2_REPORT.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    summary = {
        "generation_success_count": ok_gen,
        "evaluation_success_count": ok_eval,
        "total_experiments": len(EXPERIMENTS),
        "generation_status_csv": str(STEP2_ROOT / "generation_status.csv"),
        "evaluation_all_csv": str(STEP2_ROOT / "evaluation_all.csv"),
        "experiment_mapping_csv": str(STEP2_ROOT / "experiment_mapping_step2.csv"),
        "report_path": str(report_path),
    }
    (STEP2_ROOT / "pipeline_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
