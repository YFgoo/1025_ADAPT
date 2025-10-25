#!/usr/bin/env bash
set -Eeuo pipefail

########################################
# 给完权限改下面
########################################
PYTHON_BIN="python"
ENTRY_PY="onefitsall_anomaly_detection.py"

DATA_PATH="./converted"            # 数据根目录（包含 csv_subsets/ 或 subset_k_*.csv）
SUBSETS="0,1,2,3,4,5"
SEQ_LEN="96"
OUTPUT_DIR="./onefitsall_results"

# 超参（留空则沿用代码默认）
BATCH_SIZE="64"                    # 覆盖 batch size；留空则不传参
TRAIN_EPOCHS="10"                  # 覆盖训练轮数；留空则不传参
FEATURE_DIM=""                     # ！！这个是剪裁！！留空表示使用全部特征

# 设备
DEVICE="auto"                      # auto / cpu / cuda
CUDA_ID="0"                        # 仅当 DEVICE=cuda 时生效
########################################

# 可选参数拼接
OPT_BATCH=""
OPT_EPOCHS=""
OPT_FEATURE=""
[ -n "${BATCH_SIZE}" ]   && OPT_BATCH="--batch_size ${BATCH_SIZE}"
[ -n "${TRAIN_EPOCHS}" ] && OPT_EPOCHS="--train_epochs ${TRAIN_EPOCHS}"
[ -n "${FEATURE_DIM}" ]  && OPT_FEATURE="--feature_dim ${FEATURE_DIM}"

echo "==== OneFitsAll Runner ===="
echo "DATA_PATH   : ${DATA_PATH}"
echo "SUBSETS     : ${SUBSETS}"
echo "SEQ_LEN     : ${SEQ_LEN}"
echo "OUTPUT_DIR  : ${OUTPUT_DIR}"
echo "BATCH_SIZE  : ${BATCH_SIZE:-'(default)'}"
echo "EPOCHS      : ${TRAIN_EPOCHS:-'(default)'}"
echo "FEATURE_DIM : ${FEATURE_DIM:-'ALL'}"
echo "DEVICE      : ${DEVICE} (cuda_id=${CUDA_ID})"
echo "==========================="

set -x
"${PYTHON_BIN}" "${ENTRY_PY}" \
  --data_path "${DATA_PATH}" \
  --subset_ids "${SUBSETS}" \
  --seq_len "${SEQ_LEN}" \
  --output_dir "${OUTPUT_DIR}" \
  --device "${DEVICE}" \
  --cuda_id "${CUDA_ID}" \
  ${OPT_BATCH} \
  ${OPT_EPOCHS} \
  ${OPT_FEATURE}
set +x

echo "结果在：${OUTPUT_DIR}"
