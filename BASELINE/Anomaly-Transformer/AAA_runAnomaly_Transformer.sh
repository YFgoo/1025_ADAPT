# 文件名：run_all_subsets.sh
#!/usr/bin/env bash
set -e

export CUDA_VISIBLE_DEVICES=0

DATA_DIR="dataset_psm"
INPUT_C=18       
OUTPUT_C=18      
WIN_SIZE=100
BATCH_SIZE=64
NUM_EPOCHS=10
ANOMALY_RATIO=4.0

# 初始化结果 CSV 文件
RESULT_CSV="at_results.csv"
echo "subset,precision,recall,f1" > $RESULT_CSV

echo ">>> Start running Anomaly-Transformer on all subsets ..."
for i in {0..5}; do
  SUB_DIR="$DATA_DIR/subset_$i"
  echo "=== [subset_$i] TRAIN ==="
  python main.py \
    --mode train \
    --dataset PSM \
    --data_path "$SUB_DIR" \
    --win_size $WIN_SIZE \
    --input_c $INPUT_C \
    --output_c $OUTPUT_C \
    --batch_size $BATCH_SIZE \
    --num_epochs $NUM_EPOCHS \
    --anormly_ratio $ANOMALY_RATIO

  echo "=== [subset_$i] TEST ==="
  # 捕获测试输出结果
  TEST_OUTPUT=$(python main.py \
    --mode test \
    --dataset PSM \
    --data_path "$SUB_DIR" \
    --win_size $WIN_SIZE \
    --input_c $INPUT_C \
    --output_c $OUTPUT_C \
    --batch_size $BATCH_SIZE \
    --pretrained_model $NUM_EPOCHS \
    --anormly_ratio $ANOMALY_RATIO)

    # 提取 precision, recall, f1 并写入 CSV
  precision=$(echo "$TEST_OUTPUT" | grep -i "precision:" | grep -Eo "[0-9]+\.[0-9]+")
  recall=$(echo "$TEST_OUTPUT" | grep -i "recall:" | grep -Eo "[0-9]+\.[0-9]+")
  f1=$(echo "$TEST_OUTPUT" | grep -i "f1-score:" | grep -Eo "[0-9]+\.[0-9]+")

  echo "subset_$i,$precision,$recall,$f1" >> $RESULT_CSV

  echo ">>> subset_$i done."
done

# 计算平均值
echo ">>> Calculating average scores ..."
python - <<EOF
import pandas as pd
df = pd.read_csv("$RESULT_CSV")
mean_precision = df['precision'].mean()
mean_recall = df['recall'].mean()
mean_f1 = df['f1'].mean()
print(">>> Average Precision: {:.4f}".format(mean_precision))
print(">>> Average Recall: {:.4f}".format(mean_recall))
print(">>> Average F1: {:.4f}".format(mean_f1))
EOF

echo ">>> All subsets completed!"
