#!/usr/bin/env bash
set -Eeuo pipefail

########################################
# 给权限之后只改下面就可以
########################################
PYTHON_BIN="python"
ENTRY_PY="run_moment_arg.py"

DATA_PATH="./converted"
OUTPUT_DIR="./moment_results"
SUBSETS="0,1,2,3,4,5"

DEVICE="auto"        # auto / cpu / cuda
BATCH_SIZE="64"
EPOCHS="1"
FEATURE_DIM=""       # 空则使用全部特征
########################################

OPT_FEATURE_DIM=""
[ -n "${FEATURE_DIM}" ] && OPT_FEATURE_DIM="--feature_dim ${FEATURE_DIM}"

set -x
${PYTHON_BIN} ${ENTRY_PY} \
  --data_path "${DATA_PATH}" \
  --subset_ids "${SUBSETS}" \
  --output_dir "${OUTPUT_DIR}" \
  --device "${DEVICE}" \
  --batch_size "${BATCH_SIZE}" \
  --epochs "${EPOCHS}" \
  ${OPT_FEATURE_DIM}
set +x

echo "✅ 运行完成，结果保存于 ${OUTPUT_DIR}/"
