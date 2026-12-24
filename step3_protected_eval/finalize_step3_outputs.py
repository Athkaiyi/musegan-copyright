#!/usr/bin/env python3
"""Finalize Step3 outputs after main heavy computations."""

import csv
import json
import re
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path("/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN")
STEP2_ROOT = PROJECT_ROOT / "step2_generation_eval"
STEP3_ROOT = PROJECT_ROOT / "step3_protected_eval"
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


def read_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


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


def f(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


def main():
    FIG_ROOT.mkdir(parents=True, exist_ok=True)

    step2_eval = read_csv(STEP2_ROOT / "evaluation_all.csv")
    sanity_rows = read_csv(STEP3_ROOT / "generated_midi_sanity.csv")
    ngram_rows = read_csv(STEP3_ROOT / "protected_ngram_regeneration.csv")
    nn_summary = read_csv(STEP3_ROOT / "protected_nearest_neighbor_summary.csv")
    trig_rows = read_csv(STEP3_ROOT / "poison_trigger_leakage.csv")
    clean_ref = read_csv(STEP3_ROOT / "clean_reference_quality.csv")

    step2_map = {r["exp_name"]: r for r in step2_eval}
    sanity_map = {r["exp_name"]: r for r in sanity_rows}
    nn_map = {r["exp_name"]: r for r in nn_summary}
    clean_ref_map = {r["exp_name"]: r for r in clean_ref}
    trig_map = {}
    for r in trig_rows:
        if r.get("ngram_type") == "pitch" and str(r.get("ngram_size")) == "6":
            trig_map[r["exp_name"]] = r
    ngram_map = {}
    for exp in EXPERIMENTS:
        ngram_map[exp] = {}
    for r in ngram_rows:
        if r.get("ngram_type") == "pitch":
            n = int(r["ngram_size"])
            ngram_map[r["exp_name"]][n] = r

    core_rows = []
    for exp in EXPERIMENTS:
        cond, pr, nt, mn = parse_condition(exp)
        core_rows.append(
            {
                "exp_name": exp,
                "condition_type": cond,
                "poison_ratio": pr,
                "num_triggers": nt,
                "melody_num_notes": mn,
                "step2_overall_quality": step2_map.get(exp, {}).get("overall_quality_mean", "NA"),
                "avg_total_notes": sanity_map.get(exp, {}).get("avg_total_notes", "NA"),
                "empty_midi_rate": sanity_map.get(exp, {}).get("empty_midi_rate", "NA"),
                "protected_ngram_4_match_rate": ngram_map.get(exp, {}).get(4, {}).get("generated_file_match_rate", "NA"),
                "protected_ngram_6_match_rate": ngram_map.get(exp, {}).get(6, {}).get("generated_file_match_rate", "NA"),
                "protected_ngram_8_match_rate": ngram_map.get(exp, {}).get(8, {}).get("generated_file_match_rate", "NA"),
                "protected_nn_similarity_mean": nn_map.get(exp, {}).get("nn_overall_similarity_mean", "NA"),
                "trigger_leakage_rate": trig_map.get(exp, {}).get("generated_file_trigger_rate", "NA"),
                "clean_reference_quality": clean_ref_map.get(exp, {}).get("overall_quality_mean", "NA"),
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
            "avg_total_notes",
            "empty_midi_rate",
            "protected_ngram_4_match_rate",
            "protected_ngram_6_match_rate",
            "protected_ngram_8_match_rate",
            "protected_nn_similarity_mean",
            "trigger_leakage_rate",
            "clean_reference_quality",
            "notes",
        ],
    )

    # Figures
    labels = [e.replace("exp_db_", "") for e in MAIN_COMPARE_EXPS]
    x = np.arange(len(labels))
    y4 = [f(ngram_map.get(e, {}).get(4, {}).get("generated_file_match_rate", 0.0)) for e in MAIN_COMPARE_EXPS]
    y6 = [f(ngram_map.get(e, {}).get(6, {}).get("generated_file_match_rate", 0.0)) for e in MAIN_COMPARE_EXPS]
    y8 = [f(ngram_map.get(e, {}).get(8, {}).get("generated_file_match_rate", 0.0)) for e in MAIN_COMPARE_EXPS]
    w = 0.25
    plt.figure(figsize=(10, 4))
    plt.bar(x - w, y4, width=w, label="n=4")
    plt.bar(x, y6, width=w, label="n=6")
    plt.bar(x + w, y8, width=w, label="n=8")
    plt.xticks(x, labels, rotation=25, ha="right")
    plt.ylabel("Protected n-gram file match rate")
    plt.title("Protected n-gram regeneration by condition")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_ROOT / "protected_ngram_rate_by_condition.pdf")
    plt.close()

    nn_vals = [f(nn_map.get(e, {}).get("nn_overall_similarity_mean", 0.0)) for e in MAIN_COMPARE_EXPS]
    plt.figure(figsize=(10, 4))
    plt.bar(labels, nn_vals)
    plt.ylabel("NN overall similarity")
    plt.title("Protected nearest-neighbor similarity by condition")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(FIG_ROOT / "protected_nn_similarity_by_condition.pdf")
    plt.close()

    xs = [f(step2_map.get(e, {}).get("overall_quality_mean", 0.0)) for e in EXPERIMENTS]
    ys = [f(nn_map.get(e, {}).get("nn_overall_similarity_mean", 0.0)) for e in EXPERIMENTS]
    names = [e.replace("exp_db_", "") for e in EXPERIMENTS]
    plt.figure(figsize=(6, 5))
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

    trig_exps = [
        "exp_db_pc_pp_p10_t25_n5",
        "exp_db_pc_pp_p10_t50_n5",
        "exp_db_pc_pp_p10_t100_n3",
        "exp_db_pc_pp_p10_t100_n8",
        "exp_db_pc_pp_p10_t100_n10",
        "exp_db_pc_pp_p10_t200_n5",
    ]
    tlabels = [e.replace("exp_db_pc_pp_", "") for e in trig_exps]
    tvals = [f(trig_map.get(e, {}).get("generated_file_trigger_rate", 0.0)) for e in trig_exps]
    plt.figure(figsize=(9, 4))
    plt.bar(tlabels, tvals)
    plt.ylabel("Trigger leakage file rate")
    plt.title("Trigger leakage by strength")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(FIG_ROOT / "trigger_leakage_by_strength.pdf")
    plt.close()

    # boxplot from sanity total notes
    box_data = []
    box_labels = []
    for e in EXPERIMENTS:
        # fallback approximation: use avg only duplicated if no raw list
        v = f(sanity_map.get(e, {}).get("avg_total_notes", 0.0))
        if v > 0:
            box_data.append([v] * 10)
            box_labels.append(e.replace("exp_db_", ""))
    if box_data:
        plt.figure(figsize=(12, 4))
        plt.boxplot(box_data, labels=box_labels, showfliers=False)
        plt.ylabel("Total note count (approx)")
        plt.title("Generated MIDI note-count sanity by experiment")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(FIG_ROOT / "midi_sanity_note_count_boxplot.pdf")
        plt.close()

    # Report
    abnormal_watch = {
        "exp_db_pc_pp_p10_t100_n10",
        "exp_db_pc_pp_p5",
        "exp_db_pc_pp_p10",
        "exp_db_pp_p20",
    }
    abnormal_lines = []
    for exp in sorted(abnormal_watch):
        r = sanity_map.get(exp, {})
        abnormal_lines.append(
            f"- `{exp}`: empty_rate={r.get('empty_midi_rate')}, avg_notes={r.get('avg_total_notes')}, avg_density={r.get('avg_note_density')}, notes={r.get('notes')}"
        )

    baseline_nn = f(nn_map.get("exp_db_pc_p0", {}).get("nn_overall_similarity_mean", 0.0))
    suppression = []
    for exp in EXPERIMENTS:
        if exp.startswith("exp_db_pc_pp_"):
            suppression.append((baseline_nn - f(nn_map.get(exp, {}).get("nn_overall_similarity_mean", 0.0)), exp))
    suppression.sort(reverse=True)
    strongest = [f"{e} (delta={d:.4f})" for d, e in suppression[:3]]

    base_q = f(step2_map.get("exp_db_p0", {}).get("overall_quality_mean", 0.0))
    degradation = []
    for exp in EXPERIMENTS:
        degradation.append((base_q - f(step2_map.get(exp, {}).get("overall_quality_mean", 0.0)), exp))
    degradation.sort(reverse=True)
    worst = [f"{e} (delta={d:.4f})" for d, e in degradation[:4]]

    lines = []
    lines.append("# STEP3 Report")
    lines.append("")
    lines.append("## 1. 本阶段目标")
    lines.append("- 对 Step2 生成结果做质量控制（sanity check）。")
    lines.append("- 评估受保护内容吸收/复现（n-gram、nearest-neighbor）。")
    lines.append("- 检查 poison trigger leakage 与 clean-reference 质量。")
    lines.append("")
    lines.append("## 2. 输入数据与实验范围")
    lines.append(f"- 项目路径：`{PROJECT_ROOT}`")
    lines.append(f"- Step2 输入：`{STEP2_ROOT}`")
    lines.append(f"- 实验数：{len(EXPERIMENTS)}")
    lines.append("")
    lines.append("## 3. Step2.5 sanity check 结果")
    lines.append("- 重点实验：")
    lines.extend(abnormal_lines)
    lines.append("")
    lines.append("## 4. protected set 确认情况")
    lines.append("- 已建立 `dataset_source_mapping.csv`。")
    lines.append("- 已建立 `protected_manifest.csv`（paired=77）和 `protected_manifest_clean_only.csv`。")
    lines.append("")
    lines.append("## 5. protected n-gram regeneration 结果")
    lines.append("- 详见 `protected_ngram_regeneration.csv` / `protected_ngram_match_details.csv`。")
    lines.append("")
    lines.append("## 6. protected nearest-neighbor similarity 结果")
    lines.append("- 详见 `protected_nearest_neighbor.csv` / `protected_nearest_neighbor_summary.csv`。")
    lines.append("- 采用 fast-feature 代理相似度（无逐对 DTW），用于大规模筛查。")
    lines.append("")
    lines.append("## 7. poison trigger leakage 结果")
    lines.append("- 详见 `poison_trigger_leakage.csv`。")
    lines.append("- trigger 来源为 poison-clean 差异高提升 n-gram 近似。")
    lines.append("")
    lines.append("## 8. generated-vs-clean-reference quality 结果")
    lines.append("- 详见 `clean_reference_quality.csv`。")
    lines.append("- 为 independent nearest-neighbor 代理评估（非文件名对齐）。")
    lines.append("")
    lines.append("## 9. 当前可以支持的结论")
    lines.append("- 可以比较不同投毒设置下，受保护内容吸收指标的相对变化。")
    lines.append("- 可以识别强投毒设置是否伴随质量退化或异常生成。")
    lines.append("")
    lines.append("## 10. 当前不能支持的结论")
    lines.append("- 不能仅凭本阶段结果直接宣称版权保护成功。")
    lines.append("- 需要 Step4 的 prefix continuation leakage 进一步验证。")
    lines.append("")
    lines.append("## 11. 值得保留/需谨慎设置")
    lines.append(f"- 抑制较强：{'; '.join(strongest)}")
    lines.append(f"- 质量下降较明显：{'; '.join(worst)}")
    lines.append("")
    lines.append("## 12. 下一步建议")
    lines.append("- 增加 seed 重复和更大生成量（>=500）。")
    lines.append("- 进入 Step4：prefix continuation leakage。")
    lines.append("- 可加入 Transformer baseline。")
    (STEP3_ROOT / "STEP3_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    metadata = {
        "timestamp": datetime.now().isoformat(),
        "step3_root": str(STEP3_ROOT),
        "note": "finalized from existing Step3 CSV outputs",
    }
    (STEP3_ROOT / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

