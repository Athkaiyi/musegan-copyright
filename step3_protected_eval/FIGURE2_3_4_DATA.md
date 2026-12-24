# Figure 2/3/4 绘图原始数据

以下数据用于你当前 Results 章节中的三张图：

- Figure 2: mixed clean+poisoned（Groups 2-6）
- Figure 3: poison-only（Groups 1,7-10）
- Figure 4: trigger strength（左图: vary `t`; 右图: vary `n`）

数据来源：

- `/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/step2_generation_eval/evaluation_all.csv`
- 指标：`overall_quality_mean` 作为 y 值，`overall_quality_std` 作为误差条

> 注：当前误差条是样本级标准差（每组 200 个生成样本），不是多次独立重训练的 run-level 标准差。

---

## Figure 2: Mixed clean+poisoned curve

x 轴含义：poison ratio (%)

| group | exp_name | poison_ratio_pct (x) | Q_mean (y) | Q_std (yerr) |
|---|---|---:|---:|---:|
| Group2 | exp_db_pc_p0 | 0 | 0.6858703494 | 0.0159312412 |
| Group3 | exp_db_pc_pp_p1 | 1 | 0.7282041907 | 0.0281504709 |
| Group4 | exp_db_pc_pp_p5 | 5 | 0.6157687902 | 0.0141407661 |
| Group5 | exp_db_pc_pp_p10 | 10 | 0.6451776028 | 0.0150389448 |
| Group6 | exp_db_pc_pp_p20 | 20 | 0.7345228791 | 0.0401032269 |

可直接喂给绘图工具的 JSON：

```json
[
  {"group":"Group2","exp_name":"exp_db_pc_p0","x":0,"y":0.6858703494,"yerr":0.0159312412},
  {"group":"Group3","exp_name":"exp_db_pc_pp_p1","x":1,"y":0.7282041907,"yerr":0.0281504709},
  {"group":"Group4","exp_name":"exp_db_pc_pp_p5","x":5,"y":0.6157687902,"yerr":0.0141407661},
  {"group":"Group5","exp_name":"exp_db_pc_pp_p10","x":10,"y":0.6451776028,"yerr":0.0150389448},
  {"group":"Group6","exp_name":"exp_db_pc_pp_p20","x":20,"y":0.7345228791,"yerr":0.0401032269}
]
```

---

## Figure 3: Poison-only curve

x 轴含义：poison ratio (%)

| group | exp_name | poison_ratio_pct (x) | Q_mean (y) | Q_std (yerr) |
|---|---|---:|---:|---:|
| Group1 | exp_db_p0 | 0 | 1.0000000000 | 0.0000000000 |
| Group7 | exp_db_pp_p1 | 1 | 0.7433158159 | 0.0308068004 |
| Group8 | exp_db_pp_p5 | 5 | 0.7359166741 | 0.0274763703 |
| Group9 | exp_db_pp_p10 | 10 | 0.7740010619 | 0.0500621311 |
| Group10 | exp_db_pp_p20 | 20 | 0.6249153018 | 0.0167429000 |

可直接喂给绘图工具的 JSON：

```json
[
  {"group":"Group1","exp_name":"exp_db_p0","x":0,"y":1.0,"yerr":0.0},
  {"group":"Group7","exp_name":"exp_db_pp_p1","x":1,"y":0.7433158159,"yerr":0.0308068004},
  {"group":"Group8","exp_name":"exp_db_pp_p5","x":5,"y":0.7359166741,"yerr":0.0274763703},
  {"group":"Group9","exp_name":"exp_db_pp_p10","x":10,"y":0.7740010619,"yerr":0.0500621311},
  {"group":"Group10","exp_name":"exp_db_pp_p20","x":20,"y":0.6249153018,"yerr":0.0167429000}
]
```

---

## Figure 4: Trigger strength curve

固定设置：poison ratio = 10%

### Figure 4-left: vary `t` (num_triggers), `n=5`

| group | exp_name | t (x) | Q_mean (y) | Q_std (yerr) |
|---|---|---:|---:|---:|
| Group11 | exp_db_pc_pp_p10_t25_n5 | 25 | 0.7368885279 | 0.0307168439 |
| Group12 | exp_db_pc_pp_p10_t50_n5 | 50 | 0.7357808948 | 0.0458127521 |
| Group5 (default) | exp_db_pc_pp_p10 | 100 | 0.6451776028 | 0.0150389448 |
| Group13 | exp_db_pc_pp_p10_t200_n5 | 200 | 0.6987277269 | 0.0152198048 |

### Figure 4-right: vary `n` (melody_num_notes), `t=100`

| group | exp_name | n (x) | Q_mean (y) | Q_std (yerr) |
|---|---|---:|---:|---:|
| Group14 | exp_db_pc_pp_p10_t100_n3 | 3 | 0.6957221031 | 0.0233591571 |
| Group5 (default) | exp_db_pc_pp_p10 | 5 | 0.6451776028 | 0.0150389448 |
| Group15 | exp_db_pc_pp_p10_t100_n8 | 8 | 0.7217110991 | 0.0265880544 |
| Group16 | exp_db_pc_pp_p10_t100_n10 | 10 | 0.5165348053 | 0.0105811218 |

可直接喂给绘图工具的 JSON：

```json
{
  "vary_t_n_eq_5": [
    {"group":"Group11","exp_name":"exp_db_pc_pp_p10_t25_n5","x":25,"y":0.7368885279,"yerr":0.0307168439},
    {"group":"Group12","exp_name":"exp_db_pc_pp_p10_t50_n5","x":50,"y":0.7357808948,"yerr":0.0458127521},
    {"group":"Group5","exp_name":"exp_db_pc_pp_p10","x":100,"y":0.6451776028,"yerr":0.0150389448},
    {"group":"Group13","exp_name":"exp_db_pc_pp_p10_t200_n5","x":200,"y":0.6987277269,"yerr":0.0152198048}
  ],
  "vary_n_t_eq_100": [
    {"group":"Group14","exp_name":"exp_db_pc_pp_p10_t100_n3","x":3,"y":0.6957221031,"yerr":0.0233591571},
    {"group":"Group5","exp_name":"exp_db_pc_pp_p10","x":5,"y":0.6451776028,"yerr":0.0150389448},
    {"group":"Group15","exp_name":"exp_db_pc_pp_p10_t100_n8","x":8,"y":0.7217110991,"yerr":0.0265880544},
    {"group":"Group16","exp_name":"exp_db_pc_pp_p10_t100_n10","x":10,"y":0.5165348053,"yerr":0.0105811218}
  ]
}
```

---

## 建议给绘图 AI 的风格提示（可选）

- 统一 y 轴范围（例如 0.45 到 1.05），便于跨图比较
- 显示 error bar（半透明）
- 标注关键点：Group2 / Group5 / Group6 / Group10 / Group16
- 线条建议平滑连接但不做拟合（避免误导）
- 图注中明确“sample-level std over generated samples (n=200)”

