#!/usr/bin/env bash
set -Eeuo pipefail

########################################
# 给完权限之后只改下面一段就可以了
########################################
PYTHON_BIN="python"
MAIN_PY="/home/wyf/250827_own/weather_baseline2508/TranAD-main/main.py"
SUBSETS="0,1,2,3,4,5"
MODEL="TranAD"                      # 可选： TranAD，OmniAnomaly，MSCRED
LOG_ROOT="./logs"

EPOCHS="10"        
BATCH_SIZE="64"    
NUM_WORKERS="4"    
EXTRA_ARGS=""

########################################

# 动态拼接训练参数（留空的不加）
TRAIN_FLAGS=""
[ -n "${EPOCHS}" ]      && TRAIN_FLAGS+=" --epochs ${EPOCHS}"
[ -n "${BATCH_SIZE}" ]  && TRAIN_FLAGS+=" --batch_size ${BATCH_SIZE}"
[ -n "${NUM_WORKERS}" ] && TRAIN_FLAGS+=" --num_workers ${NUM_WORKERS}"

mkdir -p "${LOG_ROOT}/${MODEL}"
timestamp() { date +"%Y-%m-%d_%H-%M-%S"; }

echo "==== ${MODEL} Runner ===="
echo "MAIN_PY    : ${MAIN_PY}"
echo "SUBSETS    : ${SUBSETS}"
echo "TRAIN      :${TRAIN_FLAGS:-' (none)'}"
echo "EXTRA_ARGS : ${EXTRA_ARGS:-'(none)'}"
echo "LOG_ROOT   : ${LOG_ROOT}"
echo "========================="

if [ ! -f "${MAIN_PY}" ]; then
  echo "未找到 main.py: ${MAIN_PY}"; exit 1
fi

IFS=',' read -r -a SID_ARR <<< "${SUBSETS}"
for sid in "${SID_ARR[@]}"; do
  sid="$(echo "${sid}" | xargs)"; [ -z "${sid}" ] && continue
  subset="subset_${sid}"
  LOG_FILE="${LOG_ROOT}/${MODEL}/run_${subset}_$(timestamp).log"

  echo ""
  echo "运行 ${MODEL} - ${subset}（日志: ${LOG_FILE}）"
  set -x
  "${PYTHON_BIN}" "${MAIN_PY}" \
    --dataset "${subset}" \
    --model "${MODEL}" \
    ${TRAIN_FLAGS} \
    ${EXTRA_ARGS} \
    2>&1 | tee "${LOG_FILE}"
  set +x
done

echo ""
echo "完成, 日志在: ${LOG_ROOT}/${MODEL}/"
