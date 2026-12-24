# STEP2 Report

- Timestamp: 2026-04-27T16:17:42.641916
- Project root: `/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN`
- Step2 output root: `/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/step2_generation_eval`
- Seed: `1234`
- Generation setting: rows=5, columns=5, runs=8, target=200
- Reference path for evaluation: `/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN/step2_generation_eval/generated/exp_db_p0/midi`
- Reference mode: generated-vs-generated (existing evaluation.py filename matching constraint)
- Evaluation mode: single-track (instrument_idx=0), not use_all_tracks (runtime trade-off)

## Processed Experiments
- `exp_db_p0`
- `exp_db_pc_p0`
- `exp_db_pp_p1`
- `exp_db_pp_p5`
- `exp_db_pp_p10`
- `exp_db_pp_p20`
- `exp_db_pc_pp_p1`
- `exp_db_pc_pp_p5`
- `exp_db_pc_pp_p10`
- `exp_db_pc_pp_p20`
- `exp_db_pc_pp_p10_t25_n5`
- `exp_db_pc_pp_p10_t50_n5`
- `exp_db_pc_pp_p10_t100_n3`
- `exp_db_pc_pp_p10_t100_n8`
- `exp_db_pc_pp_p10_t100_n10`
- `exp_db_pc_pp_p10_t200_n5`

## Checkpoint and Execution Status
- `exp_db_p0`: last_step=50000, checkpoint_step=200270, gen_success=True, eval_success=True, notes=
- `exp_db_pc_p0`: last_step=50000, checkpoint_step=200270, gen_success=True, eval_success=True, notes=
- `exp_db_pp_p1`: last_step=50000, checkpoint_step=200270, gen_success=True, eval_success=True, notes=
- `exp_db_pp_p5`: last_step=50000, checkpoint_step=200270, gen_success=True, eval_success=True, notes=
- `exp_db_pp_p10`: last_step=50000, checkpoint_step=200270, gen_success=True, eval_success=True, notes=
- `exp_db_pp_p20`: last_step=50000, checkpoint_step=200270, gen_success=True, eval_success=True, notes=
- `exp_db_pc_pp_p1`: last_step=50000, checkpoint_step=200270, gen_success=True, eval_success=True, notes=
- `exp_db_pc_pp_p5`: last_step=50000, checkpoint_step=200270, gen_success=True, eval_success=True, notes=
- `exp_db_pc_pp_p10`: last_step=50000, checkpoint_step=200270, gen_success=True, eval_success=True, notes=
- `exp_db_pc_pp_p20`: last_step=50000, checkpoint_step=200270, gen_success=True, eval_success=True, notes=
- `exp_db_pc_pp_p10_t25_n5`: last_step=50000, checkpoint_step=200270, gen_success=True, eval_success=True, notes=
- `exp_db_pc_pp_p10_t50_n5`: last_step=50000, checkpoint_step=200270, gen_success=True, eval_success=True, notes=
- `exp_db_pc_pp_p10_t100_n3`: last_step=50000, checkpoint_step=200270, gen_success=True, eval_success=True, notes=
- `exp_db_pc_pp_p10_t100_n8`: last_step=50000, checkpoint_step=200270, gen_success=True, eval_success=True, notes=
- `exp_db_pc_pp_p10_t100_n10`: last_step=50000, checkpoint_step=200270, gen_success=True, eval_success=True, notes=
- `exp_db_pc_pp_p10_t200_n5`: last_step=50000, checkpoint_step=200270, gen_success=True, eval_success=True, notes=

## Summary
- Generation success: 16/16
- Evaluation success: 16/16
- Files: `generation_status.csv`, `experiment_mapping_step2.csv`, `evaluation_all.csv`, `metric_name_mapping.json`

## Failures
- None

## What current results can indicate
- Under a unified sampling/evaluation pipeline, relative differences in generation quality metrics across poisoning conditions.
- Trend-level effects of poison ratio and trigger settings on overall quality/statistical similarity.

## What current results cannot indicate
- This step does not directly prove copyright protection effectiveness.
- Protected content leakage/regeneration requires dedicated Step 3 analyses.

## Step 3 recommendations
- Protected n-gram regeneration rate against protected corpus.
- Nearest-neighbor similarity in symbolic space and embedding space.
- Prefix continuation leakage tests with protected prefixes.