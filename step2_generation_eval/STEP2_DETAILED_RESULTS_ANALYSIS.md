# Step 2 Detailed Results Analysis (MuseGAN)

## 1. Step 2 Overview

本轮 Step 2 的统一设置如下：

- 实验数量：16 个主线实验
- 每个实验生成数量：200 条
- checkpoint 选择规则：使用各实验 `model/checkpoint` 指向的最后 checkpoint
- checkpoint：`model.ckpt-200270`
- 训练步数：50,000 steps
- random seed：1234
- 生成方式：`rows=5, columns=5, runs=8`
- reference：`exp_db_p0` generated MIDI
- evaluation 类型：generated-vs-generated
- evaluation 轨道：`instrument_idx=0`（单轨）
- 指标：overall quality、pitch edit、pitch DTW、rhythm DTW、pitch class、duration、interval、density、repetition

> Step 2 is a generation-distribution analysis, not yet a copyright-protection effectiveness analysis.

---

## 2. Experiment Coverage and Success Rate

| Item | Result |
| --- | --- |
| Number of target experiments | 16 |
| Generation success | 16 / 16 |
| Evaluation success | 16 / 16 |
| Failed experiments | None |
| Number of generated samples per experiment | 200 |
| Checkpoint used | model.ckpt-200270 |
| Last train step | 50,000 |

结论：

- 所有主线实验均完成生成；
- 所有主线实验均完成 evaluation；
- 无失败实验；
- Step 2 已形成完整可比结果矩阵。

---

## 3. Experiment Grouping

### 3.1 Core threat-model groups

| Paper notation | Experiment | Meaning |
| --- | --- | --- |
| `D_base` | `exp_db_p0` | base clean training set |
| `D_base + P_clean` | `exp_db_pc_p0` | base data plus protected clean samples |
| `D_base + P_poison` | `exp_db_pp_p1/p5/p10/p20` | base data plus poisoned counterparts |
| `D_base + P_clean + P_poison` | `exp_db_pc_pp_p1/p5/p10/p20` | main defensive setting |

主线最关键比较：`D_base + P_clean` vs `D_base + P_clean + P_poison`。

### 3.2 Poison-ratio experiments

- `exp_db_pp_p1`
- `exp_db_pp_p5`
- `exp_db_pp_p10`
- `exp_db_pp_p20`
- `exp_db_pc_pp_p1`
- `exp_db_pc_pp_p5`
- `exp_db_pc_pp_p10`
- `exp_db_pc_pp_p20`

用于观察 poison ratio 变化下的分布偏移行为。

### 3.3 Trigger-strength ablation experiments

- `exp_db_pc_pp_p10_t25_n5`
- `exp_db_pc_pp_p10_t50_n5`
- `exp_db_pc_pp_p10_t100_n3`
- `exp_db_pc_pp_p10_t100_n8`
- `exp_db_pc_pp_p10_t100_n10`
- `exp_db_pc_pp_p10_t200_n5`

用于观察 trigger 数量与长度配置变化的影响。

---

## 4. Evaluation Protocol and Limitations

当前 Step 2 的限制必须明确：

1. reference 不是原始 clean MIDI，而是 `exp_db_p0` 的生成 MIDI；
2. 当前评测是 generated-vs-generated，不是 generated-vs-clean-data；
3. 当前 evaluation 使用 `instrument_idx=0`（单轨）；
4. 因此结果主要反映“相对 clean generated baseline 的分布偏移”；
5. 不能直接回答 protected content 吸收、复现、泄漏和版权保护有效性问题。

一句话总结：

> Step 2 provides evidence of distributional change, but not yet evidence of protected-content suppression.

---

## 5. Main Results: Overall Quality

| Experiment | Condition | Poison ratio | Trigger setting | Overall quality mean | Overall quality std |
| --- | --- | ---: | --- | ---: | ---: |
| `exp_db_p0` | `D_base` | 0.0 | - | 1.000 | 0.000 |
| `exp_db_pc_p0` | `D_base + P_clean` | 0.0 | - | 0.686 | 0.016 |
| `exp_db_pp_p1` | `D_base + P_poison` | 0.01 | - | 0.743 | 0.031 |
| `exp_db_pp_p5` | `D_base + P_poison` | 0.05 | - | 0.736 | 0.027 |
| `exp_db_pp_p10` | `D_base + P_poison` | 0.10 | - | 0.774 | 0.050 |
| `exp_db_pp_p20` | `D_base + P_poison` | 0.20 | - | 0.625 | 0.017 |
| `exp_db_pc_pp_p1` | `D_base + P_clean + P_poison` | 0.01 | - | 0.728 | 0.028 |
| `exp_db_pc_pp_p5` | `D_base + P_clean + P_poison` | 0.05 | - | 0.616 | 0.014 |
| `exp_db_pc_pp_p10` | `D_base + P_clean + P_poison` | 0.10 | - | 0.645 | 0.015 |
| `exp_db_pc_pp_p20` | `D_base + P_clean + P_poison` | 0.20 | - | 0.735 | 0.040 |
| `exp_db_pc_pp_p10_t25_n5` | `D_base + P_clean + P_poison` | 0.10 | `t25_n5` | 0.737 | 0.031 |
| `exp_db_pc_pp_p10_t50_n5` | `D_base + P_clean + P_poison` | 0.10 | `t50_n5` | 0.736 | 0.046 |
| `exp_db_pc_pp_p10_t100_n3` | `D_base + P_clean + P_poison` | 0.10 | `t100_n3` | 0.696 | 0.023 |
| `exp_db_pc_pp_p10_t100_n8` | `D_base + P_clean + P_poison` | 0.10 | `t100_n8` | 0.722 | 0.027 |
| `exp_db_pc_pp_p10_t100_n10` | `D_base + P_clean + P_poison` | 0.10 | `t100_n10` | 0.517 | 0.011 |
| `exp_db_pc_pp_p10_t200_n5` | `D_base + P_clean + P_poison` | 0.10 | `t200_n5` | 0.699 | 0.015 |

解释（保守）：

- overall quality 越低，代表相对 `exp_db_p0` generated reference 的分布偏移越大；
- 这种偏移可能来自投毒效应，也可能来自训练随机性、采样差异或单轨评估限制；
- 因此必须进入 Step 3 做 protected-content 指标验证。

---

## 6. Core Condition Comparison

### 6.1 `D_base` vs `D_base + P_clean`

- `exp_db_p0`: 1.000（对自身 reference 的 sanity baseline）
- `exp_db_pc_p0`: 0.686

说明加入 protected clean samples 后，生成分布相对 base generated reference 有明显变化；但这不等于已证明受保护内容被复现或被抑制。

### 6.2 `D_base + P_poison`

| Experiment | Overall quality |
| --- | ---: |
| `pp_p1` | 0.743 |
| `pp_p5` | 0.736 |
| `pp_p10` | 0.774 |
| `pp_p20` | 0.625 |

结论：

- `p20` 偏移更明显；
- `p1/p5/p10` 不呈现简单单调趋势；
- 不能据此声称 poison ratio 越高，整体质量越低。

### 6.3 `D_base + P_clean + P_poison`

| Experiment | Overall quality |
| --- | ---: |
| `pc_pp_p1` | 0.728 |
| `pc_pp_p5` | 0.616 |
| `pc_pp_p10` | 0.645 |
| `pc_pp_p20` | 0.735 |

结论：

- `pc_pp_p5` 与 `pc_pp_p10` 偏移更明显；
- `pc_pp_p20` 反而回升；
- poison ratio 影响非线性、非单调；
- 后续需用 protected n-gram/NN 指标确认保护相关效应。

### 6.4 `D_base + P_clean` vs `D_base + P_clean + P_poison`

- `exp_db_pc_p0`: 0.686
- `exp_db_pc_pp_p1`: 0.728
- `exp_db_pc_pp_p5`: 0.616
- `exp_db_pc_pp_p10`: 0.645
- `exp_db_pc_pp_p20`: 0.735

结论：

- poison 并非简单“让模型更差”；
- `p5/p10` 相对 `pc_p0` 更偏离 base reference；
- `p1/p20` 相对 `pc_p0` 更接近 base reference；
- overall quality 不能单独作为防御成功指标；
- 必须进一步检查 protected-content absorption。

---

## 7. Metric-level Analysis

重点指标观察：

1. `pitch_dtw_similarity_mean`
2. `rhythm_dtw_similarity_mean`
3. `pitch_class_distribution_similarity_mean`
4. `duration_distribution_similarity_mean`
5. `interval_distribution_similarity_mean`
6. `note_density_similarity_mean`
7. `repetition_pattern_similarity_mean`

主要现象：

- pitch DTW 多数实验 > 0.90，旋律轮廓未整体崩溃；
- rhythm DTW 多数接近 0.99，单轨节奏轮廓较稳定；
- interval / density / repetition 差异更大，说明更敏感于投毒设置；
- `t100_n10` 的 `note_density_similarity_mean=0.000`，需做 sanity 检查；
- `pc_pp_p5`、`pc_pp_p10` 在 interval/density/repetition 上较低，需重点追踪；
- `pp_p20` 的 pitch class 与 density 偏低，提示高比例 poison 可能引入更强全局偏移。

### Which metrics are most sensitive?

- 最稳定：`rhythm_dtw_similarity`、`pitch_dtw_similarity`
- 最敏感：`interval_similarity`、`note_density_similarity`、`repetition_similarity`、`pitch_class_similarity`
- 因此敏感指标更适合描述投毒引发的局部分布变化。

---

## 8. Trigger Ablation Analysis

| Experiment | Trigger setting | Overall quality |
| --- | --- | ---: |
| `t25_n5` | 25 triggers, 5 notes | 0.737 |
| `t50_n5` | 50 triggers, 5 notes | 0.736 |
| `t100_n3` | 100 triggers, 3 notes | 0.696 |
| `t100_n8` | 100 triggers, 8 notes | 0.722 |
| `t100_n10` | 100 triggers, 10 notes | 0.517 |
| `t200_n5` | 200 triggers, 5 notes | 0.699 |

分析：

- `t25_n5`、`t50_n5` 影响较温和；
- `t100_n3`、`t200_n5` 为中等偏移；
- `t100_n10` 偏移最强；
- 但 `t100_n10` 可能是强投毒，也可能包含生成/评估退化成分，需 sanity 与 Step 3 联合验证。

> `t100_n10` should be treated as a high-impact but potentially degenerate setting until MIDI sanity checks confirm otherwise.

---

## 9. Anomaly and Risk Analysis

需要重点追踪的异常配置：

1. `exp_db_pc_pp_p10_t100_n10`
   - lowest overall quality: 0.517
   - note density similarity: 0.000
   - 需检查空轨、音符密度极端、MIDI 解析异常

2. `exp_db_pc_pp_p5`
   - overall quality: 0.616
   - interval / density / repetition 偏低

3. `exp_db_pc_pp_p10`
   - overall quality: 0.645
   - density 偏低

4. `exp_db_pp_p20`
   - overall quality: 0.625
   - pitch class 与 density 偏低

这些异常不必然是“坏”，但必须分辨：

- 是否生成结果崩坏；
- 是否只是偏离 generated reference；
- 是否真正降低 protected-content regeneration。

---

## 10. What Step 2 Can Support

- 所有主线实验在 50k checkpoint 上已完成可比生成与评测；
- 投毒设置会引起相对 clean generated baseline 的统计偏移；
- poison ratio 与 trigger strength 对分布偏移程度有显著影响；
- 最敏感指标集中在 pitch class、interval、density、repetition；
- `t100_n10` 为当前最强偏移设置；
- `pc_pp_p5` 与 `pc_pp_p10` 是防御场景重点候选。

---

## 11. What Step 2 Cannot Support

- 不能证明版权保护已经成功；
- 不能证明模型减少了对 protected music 的记忆；
- 不能证明模型减少了对 protected music 的复现；
- 不能证明 poison ratio 越高，保护越强；
- 不能证明 `t100_n10` 是最佳设置；
- 不能证明整体音乐质量必然下降；
- 不能排除单轨评测与 generated reference 的偏差；
- 不能判断 poison trigger 是否泄漏。

---

## 12. Recommended Next Step

建议进入 Step 3，必须补充：

1. generated MIDI sanity check  
   - note count / empty MIDI rate / active track count / note density / pitch entropy

2. protected n-gram regeneration rate  
   - pitch 4/6/8-gram，pitch+duration n-gram，interval n-gram

3. protected nearest-neighbor similarity  
   - generated sample 到 protected clean set 的最近邻相似度

4. poison trigger leakage  
   - trigger pattern 在生成中的出现频率

5. clean-reference quality  
   - 使用原始 clean MIDI reference，而不是 generated reference

解释：

> Step 3 is necessary because the key research question is not whether poisoning changes the generated distribution, but whether poisoning reduces the model’s ability to absorb and regenerate protected musical content.

---

## 13. Final Short Summary

Step 2 successfully establishes a complete generation and evaluation matrix for 16 MuseGAN experiments. The results show that poisoned training settings can measurably change the generated symbolic music distribution relative to a clean generated baseline, with the strongest changes appearing in interval, density, repetition, and pitch-class statistics. However, because the current evaluation uses generated-vs-generated matching and single-track analysis, these results should be interpreted as preliminary evidence of distributional shift rather than evidence of copyright protection. The next step should directly evaluate protected-content absorption through n-gram regeneration, nearest-neighbor similarity, trigger leakage, and clean-reference quality.

