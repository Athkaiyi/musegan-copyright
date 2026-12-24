#!/usr/bin/env bash
# 在计算节点本地盘上准备 MASD、做 Gate A，再训练 0/5/10/20%。
# PROTECT_SEED 只改变 MuseGAN 的训练种子。扰动和 4 小节切分固定为种子 0，
# 这样不同训练种子用的是同一批音符。共享盘只留下配置、checkpoint、生成 MIDI 和分类器结果。
set -euo pipefail

TRAIN_SEED="${PROTECT_SEED:-0}"
DATA_SEED=0
if [[ ! "${TRAIN_SEED}" =~ ^[0-9]+$ ]]; then
  echo "PROTECT_SEED 必须是非负整数。"
  exit 1
fi

ROOT=/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN
EXP="${ROOT}/exp/protect_dose"
RESULT="${ROOT}/results/protect_dose"
TAR="${ROOT}/data/musicbert/lmd_full.tar.gz"
MAP="${ROOT}/data/musicbert/midi_genre_map.json"
WORK="/tmp/${USER}_protect_${SLURM_JOB_ID}"
MU="/gpfs/work/int/yuxuanliu2204/miniconda3/envs/musegan_env2/bin/python"
MB="/gpfs/work/int/yuxuanliu2204/miniconda3/envs/musicbert_env/bin/python"

mkdir -p "${EXP}/manifests" "${EXP}/logs" "${RESULT}/generated"
cd "${ROOT}"

avail_kb="$(df -Pk /tmp | awk 'NR==2 {print $4}')"
echo "local /tmp free KB: ${avail_kb}"
if [[ "${avail_kb}" -lt $((40 * 1024 * 1024)) ]]; then
  echo "计算节点 /tmp 不足 40GB，停止。"
  exit 1
fi

source /gpfs/work/int/yuxuanliu2204/miniconda3/bin/activate musegan_env2
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export TF_CUDNN_USE_AUTOTUNE=0
export PYTORCH_FAIRSEQ_CACHE="/gpfs/home/int/yuxuanliu2204/.cache/torch/pytorch_fairseq"
export MUSEGAN_SEED=1234
hash -r

cleanup() {
  rm -rf "${WORK}"
}
trap cleanup EXIT

echo "TRAIN_SEED=${TRAIN_SEED} DATA_SEED=${DATA_SEED} GENERATION_SEED=${MUSEGAN_SEED}"
"${MU}" - << PY
import json
from pathlib import Path
path = Path("${EXP}") / "manifests" / "run_s${TRAIN_SEED}.json"
path.write_text(json.dumps({
    "train_seed": int("${TRAIN_SEED}"),
    "poison_seed": int("${DATA_SEED}"),
    "collect_seed": int("${DATA_SEED}"),
    "generation_seed": int("${MUSEGAN_SEED}"),
    "doses": [0.0, 0.05, 0.10, 0.20],
}, indent=2) + "\n", encoding="utf-8")
print("wrote", path)
PY

echo "===== EXTRACT $(date) ====="
"${MU}" "${ROOT}/scripts/extract_masd_midis.py" "${TAR}" "${MAP}" "${WORK}/clean" 0 0

if [[ "${TRAIN_SEED}" == "0" ]]; then
  echo "===== GATE A $(date) ====="
  "${MU}" - << PY
import shutil
from pathlib import Path
src = Path("${WORK}") / "clean"
dst = Path("${WORK}") / "gate_clean"
dst.mkdir(parents=True, exist_ok=True)
names = sorted(path.name for path in src.glob("*.mid"))[:200]
for name in names:
    shutil.copy2(str(src / name), str(dst / name))
print("gate songs", len(names))
if len(names) < 2:
    raise SystemExit(1)
PY
  "${MU}" "${ROOT}/src/poison_data.py" batch \
    --input_dir "${WORK}/gate_clean" \
    --output_dir "${WORK}/gate_r20" \
    --ratio 0.20 \
    --seed "${DATA_SEED}" \
    --manifest "${EXP}/manifests/gate_a_r20.json"
  "${MB}" "${ROOT}/scripts/score_protect_style.py" \
    --clean-dir "${WORK}/gate_clean" \
    --poison-dir "${WORK}/gate_r20" \
    --output "${RESULT}/gate_a_r20.json"
  rm -rf "${WORK}/gate_clean" "${WORK}/gate_r20"
else
  echo "===== GATE A REUSE seed ${DATA_SEED} $(date) ====="
  if [[ ! -f "${RESULT}/gate_a_r20.json" ]]; then
    echo "缺少已有的 Gate A 结果，不训练。"
    exit 1
  fi
fi
read -r close flip_rate < <("${MB}" -c "import json; p=json.load(open('${RESULT}/gate_a_r20.json')); print(p['close'], p['flip_rate'])")
echo "GATE_A_CLOSE=${close} FLIP_RATE=${flip_rate}"
if [[ "${close}" != "True" ]]; then
  echo "Gate A 未通过：扰动后的 25 维读数已经离开原曲太远，不训练 MuseGAN。"
  exit 0
fi

write_config() {
  local exp_dir="$1"
  local data_path="$2"
  mkdir -p "${exp_dir}"
  sed -e "s|DATA_FILENAME|${data_path}|" -e "s|SEED|${TRAIN_SEED}|" \
    "${ROOT}/scripts/protect_train_config.yaml" > "${exp_dir}/config.yaml"
  cp "${ROOT}/exp/dose_pilot/dose_fixed_r00_s0/params.yaml" "${exp_dir}/params.yaml"
}

collect_and_train() {
  local name="$1"
  local ratio="$2"
  local midi_dir="${WORK}/clean"
  if [[ "${ratio}" != "0.00" ]]; then
    midi_dir="${WORK}/${name}"
    echo "===== POISON ${name} $(date) ====="
    "${MU}" "${ROOT}/src/poison_data.py" batch \
      --input_dir "${WORK}/clean" \
      --output_dir "${midi_dir}" \
      --ratio "${ratio}" \
      --seed "${DATA_SEED}" \
      --manifest "${EXP}/manifests/${name}.json"
  fi
  local npz="${WORK}/${name}.npz"
  echo "===== COLLECT ${name} $(date) ====="
  "${MU}" "${ROOT}/src/collect_data.py" -i "${midi_dir}" -o "${npz}" --seed "${DATA_SEED}" \
    | tee "${EXP}/logs/collect_${name}.log"
  if [[ "${ratio}" != "0.00" ]]; then
    rm -rf "${midi_dir}"
  fi
  if [[ ! -f "${npz}" ]]; then
    echo "没有切出训练数组: ${name}"
    exit 1
  fi
  local exp_dir="${EXP}/${name}"
  write_config "${exp_dir}" "${npz}"
  echo "===== TRAIN ${name} $(date) ====="
  ./scripts/run_train.sh "${exp_dir}" "0"
  rm -f "${npz}"
  echo "===== GENERATE ${name} $(date) ====="
  generate_one "${name}"
}

generate_one() {
  local name="$1"
  local exp_dir="${EXP}/${name}"
  local out_dir="${RESULT}/generated/${name}"
  local raw_dir="${out_dir}/results/inference"
  local infer_config="${exp_dir}/config_infer.yaml"
  mkdir -p "${out_dir}"
  "${MU}" - << PY
from pathlib import Path
text = Path("${exp_dir}/config.yaml").read_text()
text = text.replace("save_pianoroll_samples: false", "save_pianoroll_samples: true")
Path("${infer_config}").write_text(text)
PY
  "${MU}" "${ROOT}/step2_generation_eval/run_inference_seeded.py" \
    --checkpoint_dir "${exp_dir}/model" \
    --result_dir "${raw_dir}" \
    --params "${exp_dir}/params.yaml" \
    --config "${infer_config}" \
    --runs 8 --rows 5 --columns 5 --gpu 0 \
    2>&1 | tee "${out_dir}/generation.log"
  "${MU}" - << PY
import sys
sys.path.insert(0, "${ROOT}/step2_generation_eval")
import pipeline_step2_nopandas as step2
num, note = step2.split_npz_to_midis(
    "${raw_dir}/pianorolls/fake_x_bernoulli_sampling",
    "${out_dir}/midi",
)
print("midi", num, note)
if num != 200:
    raise SystemExit(1)
PY
  rm -rf "${raw_dir}"
}

R00_NAME="protect_r00_s${TRAIN_SEED}"
R05_NAME="protect_r05_s${TRAIN_SEED}"
R10_NAME="protect_r10_s${TRAIN_SEED}"
R20_NAME="protect_r20_s${TRAIN_SEED}"
if [[ "${TRAIN_SEED}" == "0" ]]; then
  R00_JSON="${RESULT}/generations_r00.json"
  STYLE_JSON="${RESULT}/generations_style.json"
else
  R00_JSON="${RESULT}/generations_r00_s${TRAIN_SEED}.json"
  STYLE_JSON="${RESULT}/generations_style_s${TRAIN_SEED}.json"
fi

SCORE_ARGS=()
if [[ "${CONTINUE_IF_COLLAPSED:-}" == "1" ]]; then
  SCORE_ARGS+=(--keep-going)
fi

if [[ -f "${EXP}/${R00_NAME}/model/checkpoint" && "${SKIP_R00_TRAIN:-}" == "1" ]]; then
  echo "===== USE EXISTING ${R00_NAME} $(date) ====="
  midi_count=$(find "${RESULT}/generated/${R00_NAME}/midi" -maxdepth 1 -name '*.mid' 2>/dev/null | wc -l)
  if [[ "${midi_count}" -eq 200 ]]; then
    echo "已有 200 首 ${R00_NAME} MIDI，保留原生成结果。"
  else
    generate_one "${R00_NAME}"
  fi
else
  collect_and_train "${R00_NAME}" "0.00"
fi
set +e
"${MB}" "${ROOT}/scripts/score_protect_generations.py" \
  --group "${R00_NAME}=${RESULT}/generated/${R00_NAME}/midi" \
  --output "${R00_JSON}" \
  "${SCORE_ARGS[@]}"
score_code=$?
set -e
if [[ "${score_code}" -eq 2 && "${CONTINUE_IF_COLLAPSED:-}" != "1" ]]; then
  echo "0% 生成结果塌成同一个风格，不再训练其他剂量。"
  exit 0
fi
if [[ "${score_code}" -ne 0 ]]; then
  exit "${score_code}"
fi

collect_and_train "${R05_NAME}" "0.05"
collect_and_train "${R10_NAME}" "0.10"
collect_and_train "${R20_NAME}" "0.20"
rm -rf "${WORK}/clean"

echo "===== SCORE ALL $(date) ====="
"${MB}" "${ROOT}/scripts/score_protect_generations.py" \
  --group "${R00_NAME}=${RESULT}/generated/${R00_NAME}/midi" \
  --group "${R05_NAME}=${RESULT}/generated/${R05_NAME}/midi" \
  --group "${R10_NAME}=${RESULT}/generated/${R10_NAME}/midi" \
  --group "${R20_NAME}=${RESULT}/generated/${R20_NAME}/midi" \
  --output "${STYLE_JSON}" \
  "${SCORE_ARGS[@]}"
echo "===== PROTECT EXPERIMENT DONE $(date) ====="
