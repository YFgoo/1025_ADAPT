#!/bin/bash

# 配置参数
MODEL="TranAD"
PYTHON_SCRIPT="/home/wangyifei/weather_baseline2508/TranAD-main/main.py"
OUTPUT_DIR="/home/wangyifei/weather_baseline2508/tranAD/results"
LOG_DIR="/home/wangyifei/weather_baseline2508/tranAD/logs"

# 创建输出目录
mkdir -p $OUTPUT_DIR
mkdir -p $LOG_DIR

# CSV文件路径
RESULTS_CSV="$OUTPUT_DIR/results_${MODEL}_$(date +%Y%m%d_%H%M%S).csv"

# 初始化CSV文件
echo "Dataset,Method,Precision,Recall,F1_Score,Accuracy,Threshold,Anomalies_Detected,True_Anomalies" > $RESULTS_CSV

# 用于计算平均值的数组
declare -a all_f1=()
declare -a all_precision=()
declare -a all_recall=()

echo "开始运行 $MODEL 模型，处理所有子集 (subset_0 到 subset_5)..."
echo "结果将保存到: $RESULTS_CSV"
echo "日志将保存到: $LOG_DIR"
echo "============================================="

# 循环处理所有子集
for i in {0..5}; do
    dataset="subset_$i"
    log_file="$LOG_DIR/${MODEL}_${dataset}_$(date +%Y%m%d_%H%M%S).log"
    
    echo ""
    echo "[$((i+1))/6] 正在处理 $dataset..."
    echo "日志文件: $log_file"
    
    # 运行Python脚本并保存日志
    python $PYTHON_SCRIPT --model $MODEL --dataset $dataset > $log_file 2>&1
    
    # 检查运行是否成功
    if [ $? -eq 0 ]; then
        echo "✓ $dataset 运行完成"
        
        # 从日志中提取结果
        echo "正在提取结果..."
        
        # 提取多阈值评估结果
        python3 << EOF
import re
import csv

log_file = "$log_file"
csv_file = "$RESULTS_CSV"
dataset = "$dataset"

# 读取日志文件
with open(log_file, 'r') as f:
    log_content = f.read()

# 查找多阈值评估结果部分
results = {}
methods = ['mean', 'mean+std', 'mean+2std', 'percentile_90', 'percentile_95', 'percentile_99', 'percentile_99.5']

for method in methods:
    pattern = f"{method.upper()}:(.*?)(?={'|'.join([m.upper() for m in methods if m != method])}|最佳方法|$)"
    match = re.search(pattern, log_content, re.DOTALL | re.IGNORECASE)
    
    if match:
        method_content = match.group(1)
        
        # 提取指标
        precision_match = re.search(r'Precision:\s*([\d.]+)', method_content)
        recall_match = re.search(r'Recall:\s*([\d.]+)', method_content)
        f1_match = re.search(r'F1-Score:\s*([\d.]+)', method_content)
        accuracy_match = re.search(r'Accuracy:\s*([\d.]+)', method_content)
        threshold_match = re.search(r'Threshold:\s*([\d.]+)', method_content)
        detected_match = re.search(r'Detected:\s*(\d+)/', method_content)
        true_anomalies_match = re.search(r'True Anomalies:\s*(\d+)', method_content)
        
        if all([precision_match, recall_match, f1_match, accuracy_match, threshold_match]):
            results[method] = {
                'precision': float(precision_match.group(1)),
                'recall': float(recall_match.group(1)),
                'f1': float(f1_match.group(1)),
                'accuracy': float(accuracy_match.group(1)),
                'threshold': float(threshold_match.group(1)),
                'anomalies_detected': int(detected_match.group(1)) if detected_match else 0,
                'true_anomalies': int(true_anomalies_match.group(1)) if true_anomalies_match else 0
            }

# 写入CSV文件
with open(csv_file, 'a', newline='') as csvfile:
    writer = csv.writer(csvfile)
    for method, metrics in results.items():
        writer.writerow([
            dataset,
            method,
            f"{metrics['precision']:.4f}",
            f"{metrics['recall']:.4f}",
            f"{metrics['f1']:.4f}",
            f"{metrics['accuracy']:.4f}",
            f"{metrics['threshold']:.6f}",
            metrics['anomalies_detected'],
            metrics['true_anomalies']
        ])

print(f"✓ 已提取 {len(results)} 个方法的结果到CSV文件")

# 输出最佳结果到控制台
if results:
    best_method = max(results.keys(), key=lambda x: results[x]['f1'])
    best_metrics = results[best_method]
    print(f"最佳方法: {best_method}")
    print(f"F1: {best_metrics['f1']:.4f}, Precision: {best_metrics['precision']:.4f}, Recall: {best_metrics['recall']:.4f}")
EOF
        
    else
        echo "✗ $dataset 运行失败，请检查日志文件: $log_file"
    fi
    
    echo "----------------------------------------"
done

echo ""
echo "所有子集处理完成！"
echo ""

# 计算平均值和生成汇总报告
echo "正在生成汇总报告..."

python3 << 'EOF'
import pandas as pd
import numpy as np

# 读取CSV文件
csv_file = "RESULTS_CSV_PLACEHOLDER"
try:
    df = pd.read_csv(csv_file)
    
    print("="*60)
    print("汇总报告")
    print("="*60)
    
    # 按方法分组计算统计信息
    methods = df['Method'].unique()
    
    summary_data = []
    
    for method in methods:
        method_df = df[df['Method'] == method]
        
        if len(method_df) > 0:
            mean_f1 = method_df['F1_Score'].astype(float).mean()
            mean_precision = method_df['Precision'].astype(float).mean()
            mean_recall = method_df['Recall'].astype(float).mean()
            mean_accuracy = method_df['Accuracy'].astype(float).mean()
            
            std_f1 = method_df['F1_Score'].astype(float).std()
            std_precision = method_df['Precision'].astype(float).std()
            std_recall = method_df['Recall'].astype(float).std()
            
            summary_data.append({
                'Method': method,
                'Mean_F1': mean_f1,
                'Std_F1': std_f1,
                'Mean_Precision': mean_precision,
                'Std_Precision': std_precision,
                'Mean_Recall': mean_recall,
                'Std_Recall': std_recall,
                'Mean_Accuracy': mean_accuracy,
                'Count': len(method_df)
            })
            
            print(f"\n{method.upper()}:")
            print(f"  F1-Score:  {mean_f1:.4f} ± {std_f1:.4f}")
            print(f"  Precision: {mean_precision:.4f} ± {std_precision:.4f}")
            print(f"  Recall:    {mean_recall:.4f} ± {std_recall:.4f}")
            print(f"  Accuracy:  {mean_accuracy:.4f}")
            print(f"  数据集数量: {len(method_df)}")
    
    # 保存汇总结果
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        summary_df = summary_df.sort_values('Mean_F1', ascending=False)
        
        summary_file = csv_file.replace('.csv', '_summary.csv')
        summary_df.to_csv(summary_file, index=False)
        
        print(f"\n{'='*60}")
        print(f"最佳方法 (按平均F1分数排序):")
        best_method = summary_df.iloc[0]
        print(f"方法: {best_method['Method']}")
        print(f"平均F1: {best_method['Mean_F1']:.4f} ± {best_method['Std_F1']:.4f}")
        print(f"平均Precision: {best_method['Mean_Precision']:.4f} ± {best_method['Std_Precision']:.4f}")
        print(f"平均Recall: {best_method['Mean_Recall']:.4f} ± {best_method['Std_Recall']:.4f}")
        print("="*60)
        
        print(f"\n汇总结果已保存到: {summary_file}")
    
    print(f"\n详细结果文件: {csv_file}")
    print(f"总共处理了 {df['Dataset'].nunique()} 个数据集")
    print(f"使用了 {len(methods)} 种阈值方法")
    
except FileNotFoundError:
    print(f"错误: 找不到结果文件 {csv_file}")
except Exception as e:
    print(f"处理结果时发生错误: {e}")
    
EOF

# 替换占位符为实际的CSV文件路径
sed -i "s|RESULTS_CSV_PLACEHOLDER|$RESULTS_CSV|g" /tmp/summary_script.py 2>/dev/null || true

# 重新运行汇总脚本，使用正确的文件路径
python3 << EOF
import pandas as pd
import numpy as np

csv_file = "$RESULTS_CSV"
try:
    df = pd.read_csv(csv_file)
    
    print("="*60)
    print("汇总报告")
    print("="*60)
    
    # 按方法分组计算统计信息
    methods = df['Method'].unique()
    
    summary_data = []
    
    for method in methods:
        method_df = df[df['Method'] == method]
        
        if len(method_df) > 0:
            mean_f1 = method_df['F1_Score'].astype(float).mean()
            mean_precision = method_df['Precision'].astype(float).mean()
            mean_recall = method_df['Recall'].astype(float).mean()
            mean_accuracy = method_df['Accuracy'].astype(float).mean()
            
            std_f1 = method_df['F1_Score'].astype(float).std()
            std_precision = method_df['Precision'].astype(float).std()
            std_recall = method_df['Recall'].astype(float).std()
            
            summary_data.append({
                'Method': method,
                'Mean_F1': mean_f1,
                'Std_F1': std_f1,
                'Mean_Precision': mean_precision,
                'Std_Precision': std_precision,
                'Mean_Recall': mean_recall,
                'Std_Recall': std_recall,
                'Mean_Accuracy': mean_accuracy,
                'Count': len(method_df)
            })
            
            print(f"\n{method.upper()}:")
            print(f"  F1-Score:  {mean_f1:.4f} ± {std_f1:.4f}")
            print(f"  Precision: {mean_precision:.4f} ± {std_precision:.4f}")
            print(f"  Recall:    {mean_recall:.4f} ± {std_recall:.4f}")
            print(f"  Accuracy:  {mean_accuracy:.4f}")
            print(f"  数据集数量: {len(method_df)}")
    
    # 保存汇总结果
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        summary_df = summary_df.sort_values('Mean_F1', ascending=False)
        
        summary_file = csv_file.replace('.csv', '_summary.csv')
        summary_df.to_csv(summary_file, index=False)
        
        print(f"\n{'='*60}")
        print(f"最佳方法 (按平均F1分数排序):")
        best_method = summary_df.iloc[0]
        print(f"方法: {best_method['Method']}")
        print(f"平均F1: {best_method['Mean_F1']:.4f} ± {best_method['Std_F1']:.4f}")
        print(f"平均Precision: {best_method['Mean_Precision']:.4f} ± {best_method['Std_Precision']:.4f}")
        print(f"平均Recall: {best_method['Mean_Recall']:.4f} ± {best_method['Std_Recall']:.4f}")
        print("="*60)
        
        print(f"\n汇总结果已保存到: {summary_file}")
    
    print(f"\n详细结果文件: {csv_file}")
    if not df.empty:
        print(f"总共处理了 {df['Dataset'].nunique()} 个数据集")
        print(f"使用了 {len(methods)} 种阈值方法")
    
except FileNotFoundError:
    print(f"错误: 找不到结果文件 {csv_file}")
except Exception as e:
    print(f"处理结果时发生错误: {e}")
EOF

echo ""
echo "全部完成！"
echo "结果文件位置:"
echo "  - 详细结果: $RESULTS_CSV"
echo "  - 汇总结果: ${RESULTS_CSV%.*}_summary.csv"
echo "  - 日志文件: $LOG_DIR/"