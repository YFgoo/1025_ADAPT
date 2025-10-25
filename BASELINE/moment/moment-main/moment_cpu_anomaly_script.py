#!/usr/bin/env python3
"""
改进的MOMENT异常检测（最小改动参数化版本）
——仅新增命令行参数，不改任何原逻辑
"""

import os
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.preprocessing import StandardScaler
import argparse
import warnings
warnings.filterwarnings('ignore')

def load_moment_model(device):
    try:
        from momentfm import MOMENTPipeline
        from transformers import T5Config

        print(f"加载MOMENT模型 ({device}) ...")
        config = T5Config.from_pretrained('AutonLab/MOMENT-1-large')
        model = MOMENTPipeline(config, model_kwargs={'task_name': 'reconstruction'})
        model.init()
        model = model.to(device).eval()
        print(f"使用设备: {device}")
        return model, device
    except Exception as e:
        print(f"模型加载失败: {e}")
        return None, None

def load_data(data_path, subset_id):
    csv_subsets_path = os.path.join(data_path, "csv_subsets")
    if os.path.exists(csv_subsets_path):
        base_path = csv_subsets_path
    else:
        base_path = data_path
    
    train_file = f"{base_path}/subset_{subset_id}_train.csv"
    test_file = f"{base_path}/subset_{subset_id}_test.csv"
    label_file = f"{base_path}/subset_{subset_id}_test_labels.csv"
    
    train_df = pd.read_csv(train_file)
    test_df = pd.read_csv(test_file)
    labels_df = pd.read_csv(label_file)
    
    return train_df, test_df, labels_df

# 以下函数：完全原样保留
def create_sliding_windows_improved(data, window_size=64, step_size=16):
    n_timesteps, n_features = data.shape
    windows = []
    window_positions = []  
    for start in range(0, n_timesteps - window_size + 1, step_size):
        end = start + window_size
        window = data[start:end, :].T
        windows.append(window)
        window_positions.append((start, end))
    return np.array(windows), window_positions

def pointwise_anomaly_detection(model, data, device, window_size=64, step_size=16):
    n_timesteps, n_features = data.shape
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)
    windows, positions = create_sliding_windows_improved(data_scaled, window_size, step_size)
    print(f"创建了 {len(windows)} 个窗口 (窗口大小: {window_size}, 步长: {step_size})")

    point_scores = np.zeros(n_timesteps)
    point_counts = np.zeros(n_timesteps)
    model.eval()
    with torch.no_grad():
        for i, (window, (start, end)) in enumerate(zip(windows, positions)):
            window_tensor = torch.FloatTensor(window).unsqueeze(0).to(device)
            output = model(x_enc=window_tensor)
            reconstruction_errors = torch.mean((window_tensor - output.reconstruction) ** 2, dim=1).squeeze()
            reconstruction_errors = reconstruction_errors.cpu().numpy()
            point_scores[start:end] += reconstruction_errors
            point_counts[start:end] += 1
            if (i + 1) % 20 == 0:
                print(f"  处理进度: {i+1}/{len(windows)}")
    point_scores = point_scores / (point_counts + 1e-8)
    return point_scores

def adaptive_threshold_selection(anomaly_scores, labels, percentile_range=(85, 99)):
    best_f1 = 0
    best_threshold = None
    best_predictions = None
    best_metrics = None
    percentiles = np.linspace(percentile_range[0], percentile_range[1], 15)
    for percentile in percentiles:
        threshold = np.percentile(anomaly_scores, percentile)
        predictions = (anomaly_scores > threshold).astype(int)
        if np.sum(predictions) == 0:
            continue
        precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary', zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
            best_predictions = predictions
            best_metrics = (precision, recall, f1)
    if best_predictions is None:
        threshold = np.percentile(anomaly_scores, 95)
        predictions = (anomaly_scores > threshold).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary', zero_division=0)
        best_metrics = (precision, recall, f1)
        best_threshold = threshold
        best_predictions = predictions
    return best_threshold, best_predictions, best_metrics

def multi_scale_detection(model, data, device, labels):
    print("多尺度异常检测...")
    window_configs = [
        (32, 8),
        (64, 16),
        (128, 32),
    ]
    all_scores = []
    all_weights = []
    for window_size, step_size in window_configs:
        print(f"\n处理窗口大小: {window_size}, 步长: {step_size}")
        try:
            scores = pointwise_anomaly_detection(model, data, device, window_size, step_size)
            temp_threshold = np.percentile(scores, 95)
            temp_predictions = (scores > temp_threshold).astype(int)
            _, _, temp_f1, _ = precision_recall_fscore_support(labels, temp_predictions, average='binary', zero_division=0)
            weight = max(temp_f1, 0.1)
            all_scores.append(scores)
            all_weights.append(weight)
            print(f"  窗口 {window_size}: 权重 = {weight:.3f}")
        except Exception as e:
            print(f"  窗口 {window_size} 失败: {e}")
            continue
    if not all_scores:
        return None
    weights = np.array(all_weights) / np.sum(all_weights)
    final_scores = np.zeros_like(all_scores[0])
    for score, weight in zip(all_scores, weights):
        final_scores += score * weight
    print(f"多尺度融合完成，权重: {weights}")
    return final_scores

def run_improved_anomaly_detection(data_path, subset_id, model, device):
    print(f"\n{'='*60}")
    print(f"改进的MOMENT异常检测 - Subset {subset_id}")
    print(f"{'='*60}")

    train_df, test_df, labels_df = load_data(data_path, subset_id)
    print(f"数据形状: Train {train_df.shape}, Test {test_df.shape}, Labels {labels_df.shape}")
    labels = labels_df.values.flatten()

    anomaly_scores_multiscale = multi_scale_detection(model, test_df.values, device, labels)
    if anomaly_scores_multiscale is not None:
        threshold, predictions, (precision, recall, f1) = adaptive_threshold_selection(anomaly_scores_multiscale, labels)
        try:
            auc = roc_auc_score(labels, anomaly_scores_multiscale)
        except:
            auc = 0.5
        print(f"\n改进的MOMENT结果 (Subset {subset_id}):")
        print(f"Precision: {precision:.4f} Recall: {recall:.4f} F1: {f1:.4f} AUC: {auc:.4f}")
        return dict(subset_id=subset_id, precision=precision, recall=recall, f1=f1, auc=auc)
    else:
        print("多尺度失败，回退到单尺度。")
        return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--subset_ids', type=str, default='0,1')
    parser.add_argument('--output_dir', type=str, default='./moment_improved_results')
    parser.add_argument('--device', type=str, default='auto', choices=['auto','cpu','cuda'])
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--feature_dim', type=int, default=None)
    args = parser.parse_args()

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    elif args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    model, device = load_moment_model(device)
    if model is None:
        print("模型加载失败，退出")
        return

    os.makedirs(args.output_dir, exist_ok=True)
    subset_ids = [int(x.strip()) for x in args.subset_ids.split(',')]
    all_results = []

    for subset_id in subset_ids:
        result = run_improved_anomaly_detection(args.data_path, subset_id, model, device)
        if result:
            all_results.append(result)

    if all_results:
        df = pd.DataFrame(all_results)
        df.to_csv(os.path.join(args.output_dir, "moment_results.csv"), index=False)
        print(df)

if __name__ == "__main__":
    main()
