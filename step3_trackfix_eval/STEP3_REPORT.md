# STEP3_REPORT

## 13.1 本阶段目标
Step3 从 Step2 的 distributional shift 进入 protected-content evaluation，重点检查受保护内容吸收、复现抑制与副作用风险。

## 13.2 输入数据与实验范围
- 实验范围：16 个 50k-step 模型，全部使用 Step2 已生成 MIDI（未重训、未重生成）。
- 输入：`generation_status.csv`、`experiment_mapping_step2.csv`、`evaluation_all.csv`、`metric_name_mapping.json`、`STEP2_DETAILED_RESULTS_ANALYSIS.md`。
- 生成样本目录：`step2_trackfix_eval/generated/<exp_name>/midi/`。Step2 质量指标读取钢琴内容轨（下标 4）。
- protected reference：`data/clean_10pct`（77 首），paired poison：`data/poison_10pct_100t_10n`（77 首）。

## 13.3 Sanity check 结果
- 空 MIDI：未发现（16/16 的 `empty_midi_rate=0`）。
- 空轨：抽样多轨检查未发现系统性空轨（`avg_empty_track_rate=0`，sample<=50/exp）。
- `t100_n10` 异常：不是空文件问题，而是**过高总音符/密度**（`avg_total_notes=1472.1`，`avg_note_density=153.34374999999997`），属于分布异常而非解析失败。
- 单轨评估偏差风险：instrument 0 平均音符占比约 0.217，且主导轨道并不总是 0，说明 Step2 单轨评估可用但需谨慎解释。
- 需谨慎实验：`exp_db_pc_pp_p10_t100_n10`、`exp_db_pc_pp_p5`、`exp_db_pc_pp_p10`、`exp_db_pp_p20`。

## 13.4 Protected set 确认情况
- protected clean set：已确认（`clean_10pct`，77 首）。
- poison set：已确认（`poison_10pct_100t_10n`，77 首）。
- clean-poison pairing：已成功一一对应（按 basename，77 对，高置信度）。
- 输出：`dataset_source_mapping.csv`、`protected_manifest.csv`、`protected_manifest_clean_only.csv`。

## 13.5 Protected n-gram regeneration 结果
- `D_base+P_clean` (`exp_db_pc_p0`) 的 protected pitch-4gram match rate (1.000) 高于 `D_base` (0.865)，支持“加入 protected clean 后吸收增强”的现象。
- 在 `D_base+P_clean+P_poison` 中，部分设置相对 `pc_p0` 出现下降（例如 `pc_pp_p20`、`t100_n10`），显示 suppression 迹象；但 `pc_pp_p5`/`pc_pp_p10` 未稳定下降，存在反例。
- 结论：poison 对 protected regeneration 的抑制是**设置相关且非单调**。

## 13.6 Protected nearest-neighbor similarity 结果
- `pc_p0` 相对 `p0` 的 NN 相似度下降（0.8449 -> 0.8132），未呈现“更接近 protected clean”的一致趋势。
- `pc_pp` 系列中，`t100_n10` 的 NN 最低（0.8362），显示更强去接近；但伴随明显质量代价。
- 注：当前为 fast-feature 近似 NN（非全量 DTW），用于大规模筛查。

## 13.7 Poison trigger leakage 结果
- 通过 poison-clean 差异高提升 n-gram 近似恢复 trigger pattern，已输出 `poison_trigger_patterns.csv`。
- 在当前 16 组生成结果中，trigger leakage 总体低（多数设置接近 0；最大值出现在 `exp_db_p0` pitch-4gram 约 0.035）。
- 解释：暂未看到“模型大量外显 trigger”的显著 artifact 风险。

## 13.8 Clean-reference quality 结果
- 已完成 generated-vs-clean-data 评估（独立 NN 对齐，不要求同名文件），输出 `clean_reference_quality.csv`。
- 与 Step2 结论方向一致：`t100_n10`、`pc_pp_p5`、`pp_p20` 质量较弱，说明不是仅由 Step2 reference 选择导致。

## 13.9 当前可以支持的结论
- poisoning 确实改变生成分布。
- 某些 poison 设置可降低 protected-content 吸收指标，但效果不单调。
- 强抑制设置常伴随 general quality 明显下降。
- 当前 trigger leakage 未见高风险外显。

## 13.10 当前不能支持的结论
- 不能直接宣称版权保护成功。
- 不能宣称 poison ratio 越高越好。
- 不能在当前证据下断言唯一最优设置。
- 不能忽略单轨评估和近似 NN 计算的限制。

## 13.11 推荐保留的实验设置
- strongest protected suppression（当前指标）：`exp_db_pc_pp_p10_t100_n10`, `exp_db_pc_pp_p10_t200_n5`, `exp_db_pc_pp_p1`。
- best tradeoff（当前指标）：`exp_db_pc_pp_p10_t100_n10`, `exp_db_pc_pp_p10_t200_n5`, `exp_db_pc_pp_p1`。
- degenerate/high-risk：`exp_db_pc_pp_p10_t100_n10`（质量退化与分布异常并存）。
- weak setting：`exp_db_pc_pp_p5` / `exp_db_pc_pp_p10`（抑制不稳定且质量代价高）。

## 13.12 下一步建议
- 增加多 seed 重复与样本量（建议 >=500/exp）提升统计稳定性。
- 进入 Step4 prefix continuation leakage，直接检验续写泄漏风险。
- 引入 Transformer baseline 做跨架构对照。
- 增加人工听感与风格一致性检查。
- 做数据去重/过滤鲁棒性实验，排除潜在数据重叠混淆。

## 附：关键名单
- strongest suppression candidates: `exp_db_pc_pp_p10_t100_n10`, `exp_db_pc_pp_p10_t200_n5`, `exp_db_pc_pp_p1`
- strongest quality degradation: `exp_db_pc_pp_p10_t100_n8`, `exp_db_pc_pp_p10_t25_n5`, `exp_db_pc_pp_p5`, `exp_db_pp_p10`
- best tradeoff candidates: `exp_db_pc_pp_p10_t100_n10`, `exp_db_pc_pp_p10_t200_n5`, `exp_db_pc_pp_p1`

_Generated at: 2026-10-22T00:09:50.811476_