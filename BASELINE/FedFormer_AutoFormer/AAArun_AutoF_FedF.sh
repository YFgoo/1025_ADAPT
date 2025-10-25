#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"

# ===== 脚本路径 =====
SCRIPT="${SCRIPT:-AAArun_AutoFormer.py}"   #可选：AAArun_AutoFormer.py或AAAFedFormer.py

# ===== 数据与子集 =====
DATA_ROOT="${DATA_ROOT:-./converted/csv_subsets}"   # csv_subsets 的上层目录
SUBSETS="${SUBSETS:-0,1,2,3,4,5}"                   # 逗号分隔：0,1,2,...

# ===== 输出与中间文件 =====
OUT_CSV="${OUT_CSV:-./results/metrics_autoformerA.csv}"
SAVE_DIFFS="${SAVE_DIFFS:-1}"                       # 1=保存 diffs, 0=不保存

# ===== 训练/模型超参（与你脚本里的默认一致或更常用值）=====
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-2}"
LR="${LR:-1e-4}"
TLEN="${TLEN:-100}"
PLEN="${PLEN:-5}"
NDIM="${NDIM:-}"                                    # 空则自动用数据列数
E_LAYERS="${E_LAYERS:-2}"
D_LAYERS="${D_LAYERS:-2}"
SHUFFLE="${SHUFFLE:-1}"                             # 1=开启 shuffle, 0=关闭
DEVICE="${DEVICE:-}"                                # 可设为 cpu 或 cuda；空则保持默认(None)
MODEL_PATH="${MODEL_PATH:-AutFModelCPUFilter.pth}"
EARLY_STOP="${EARLY_STOP:-3}"

# ===== 组装命令 =====
CMD=( "$PYTHON_BIN" "$SCRIPT"
  --data_root "$DATA_ROOT"
  --subsets "$SUBSETS"
  --out_csv "$OUT_CSV"
  --epochs "$EPOCHS"
  --batch_size "$BATCH_SIZE"
  --num_workers "$NUM_WORKERS"
  --lr "$LR"
  --tlen "$TLEN"
  --plen "$PLEN"
  --e_layers "$E_LAYERS"
  --d_layers "$D_LAYERS"
  --model_path "$MODEL_PATH"
  --early_stop "$EARLY_STOP"
)

# 可选布尔开关
if [[ "${SHUFFLE}" == "1" ]]; then
  CMD+=( --shuffle )
fi
if [[ "${SAVE_DIFFS}" == "1" ]]; then
  CMD+=( --save-diffs )
fi

# 可选参数（仅当非空时添加）
if [[ -n "${NDIM}" ]]; then
  CMD+=( --ndim "$NDIM" )
fi
if [[ -n "${DEVICE}" ]]; then
  CMD+=( --device "$DEVICE" )
fi

echo "[Run] ${CMD[*]}"
exec "${CMD[@]}"
