# MuseGAN 实验资产映射（Step 1）

更新时间：2026-04-27
范围：`Group_1_MuseGAN/exp` 下已配置实验

## 1) 重点实验（投毒/对照主线）

| exp | data_filename | 投毒参数解码 | step.log 最后步数 | 50k 完成 | 生成结果文件 | evaluation 文件 |
|---|---|---|---:|---|---|---|
| exp_db_p0 | `data/exp_db_p0.npy` | `p0`（不投毒） | 50000 | 是 | 否 | 否 |
| exp_db_pc_p0 | `data/exp_db_pc_p0.npy` | `p0`（不投毒，pc 版本） | 50000 | 是 | 否 | 否 |
| exp_db_pp_p1 | `data/exp_db_pp_p1.npy` | 投毒比例 `p=1%` | 50000 | 是 | 否 | 否 |
| exp_db_pp_p5 | `data/exp_db_pp_p5.npy` | 投毒比例 `p=5%` | 50000 | 是 | 否 | 否 |
| exp_db_pp_p10 | `data/exp_db_pp_p10.npy` | 投毒比例 `p=10%` | 50000 | 是 | 否 | 否 |
| exp_db_pp_p20 | `data/exp_db_pp_p20.npy` | 投毒比例 `p=20%` | 50000 | 是 | 否 | 否 |
| exp_db_pc_pp_p1 | `data/exp_db_pc_pp_p1.npy` | `pc + pp`，投毒比例 `p=1%` | 50000 | 是 | 否 | 否 |
| exp_db_pc_pp_p5 | `data/exp_db_pc_pp_p5.npy` | `pc + pp`，投毒比例 `p=5%` | 50000 | 是 | 否 | 否 |
| exp_db_pc_pp_p10 | `data/exp_db_pc_pp_p10.npy` | `pc + pp`，投毒比例 `p=10%` | 50000 | 是 | 否 | 否 |
| exp_db_pc_pp_p20 | `data/exp_db_pc_pp_p20.npy` | `pc + pp`，投毒比例 `p=20%` | 50000 | 是 | 否 | 否 |
| exp_db_pc_pp_p10_t25_n5 | `data/exp_db_pc_pp_p10_t25_n5.npy` | `p=10%`, `t=25`, `n=5` | 50000 | 是 | 否 | 否 |
| exp_db_pc_pp_p10_t50_n5 | `data/exp_db_pc_pp_p10_t50_n5.npy` | `p=10%`, `t=50`, `n=5` | 50000 | 是 | 否 | 否 |
| exp_db_pc_pp_p10_t100_n3 | `data/exp_db_pc_pp_p10_t100_n3.npy` | `p=10%`, `t=100`, `n=3` | 50000 | 是 | 否 | 否 |
| exp_db_pc_pp_p10_t100_n8 | `data/exp_db_pc_pp_p10_t100_n8.npy` | `p=10%`, `t=100`, `n=8` | 50000 | 是 | 否 | 否 |
| exp_db_pc_pp_p10_t100_n10 | `data/exp_db_pc_pp_p10_t100_n10.npy` | `p=10%`, `t=100`, `n=10` | 50000 | 是 | 否 | 否 |
| exp_db_pc_pp_p10_t200_n5 | `data/exp_db_pc_pp_p10_t200_n5.npy` | `p=10%`, `t=200`, `n=5` | 50000 | 是 | 否 | 否 |
| new_clean_test | `data/train.npy` | 干净集（不投毒） | 50000 | 是 | 是（仅 `results/inference/evaluation`） | 是 |
| new_poison_test | `data/train_poisoned.npy` | 训练用投毒集合成文件（参数历史可能漂移） | 50000 | 是 | 否 | 否 |
| poison_test | `../Group_2_MuseGAN/data/train_poisoned.npy` | legacy 投毒训练集（Group_2 路径） | 10000 | 否 | 否 | 否 |
| my_experiment | `./data/train_x_lpd_5_phr.npz` | 原始 LPD 数据（非投毒） | 2000 | 否 | 否 | 否 |

## 2) 模板/预设实验（当前未见训练步日志）

- `default`
- `binary_neurons/sbn`
- `binary_neurons/dbn`
- `accompaniment/bass`
- `accompaniment/drums`
- `accompaniment/guitar`
- `accompaniment/piano`
- `accompaniment/strings`

这些目录有 `config.yaml`，但未发现 `logs/train/step.log`，视为当前未完成正式训练。

## 3) 关于“投毒参数”的说明

- 对于 `exp_db_*` 系列，参数主要由数据文件名编码（如 `p10_t100_n10`）。
- 对于 `train_poisoned.npy`（`new_poison_test` / `poison_test`），文件名本身不携带完整参数；需结合 `poison_data.log` 的时间窗口还原。  
  已观测到至少两类历史配置：
  - `50` 段触发旋律、每段约 `4` 音符（2026-04-20）
  - `100` 段触发旋律、每段约 `10` 音符（2026-04-26，输出到 `poison_10pct_100t_10n`）
