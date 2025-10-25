#!/usr/bin/env python3

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.preprocessing import StandardScaler
import argparse
import warnings
warnings.filterwarnings('ignore')

# 尝试导入One Fits All的模型
def import_onefitsall_models():
    try:
        from models.GPT4TS import Model as GPT4TS
        print("成功从models.GPT4TS导入")
        return GPT4TS
    except ImportError:
        try:
            sys.path.append('./models')
            from GPT4TS import Model as GPT4TS
            print("成功从models目录导入GPT4TS")
            return GPT4TS
        except ImportError:
            try:
                import glob
                model_files = glob.glob('./models/*GPT*.py')
                if model_files:
                    print(f"找到模型文件: {model_files}")
                
                possible_names = ['gpt4ts', 'GPT4TS', 'gpt_4ts', 'model']
                for name in possible_names:
                    try:
                        exec(f"from models.{name} import Model as GPT4TS")
                        print(f"成功从models.{name}导入")
                        return locals().get('GPT4TS')
                    except:
                        continue
                
                print("无法导入One Fits All模型")
                return None
            except Exception as e:
                print(f"导入失败: {e}")
                return None

class SimplifiedGPT4TS(nn.Module):

    def __init__(self, configs):
        super().__init__()
        
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len  
        self.enc_in = configs.enc_in
        self.d_model = configs.d_model
        self.n_heads = configs.n_heads
        self.d_ff = configs.d_ff
        self.dropout = configs.dropout
        self.activation = configs.activation
        
        self.input_projection = nn.Linear(self.enc_in, self.d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.d_ff,
            dropout=self.dropout,
            activation=self.activation,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=6)
        
        self.pos_encoding = nn.Parameter(torch.randn(1, self.seq_len, self.d_model))
        
        self.output_projection = nn.Linear(self.d_model, self.enc_in)
        self.dropout_layer = nn.Dropout(self.dropout)
        
    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        # x_enc: (batch_size, seq_len, enc_in)
        x = self.input_projection(x_enc)  # (batch_size, seq_len, d_model)
        x = x + self.pos_encoding
        x = self.dropout_layer(x)
        encoded = self.transformer_encoder(x)  # (batch_size, seq_len, d_model)
        reconstructed = self.output_projection(encoded)  # (batch_size, seq_len, enc_in)
        return reconstructed

class OneForAllConfig:
    def __init__(self, enc_in, seq_len=96, pred_len=1):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.dec_in = enc_in
        self.c_out = enc_in
        
        self.d_model = 512
        self.d_ff = 2048
        self.n_heads = 8
        self.e_layers = 6
        self.dropout = 0.1
        self.activation = 'gelu'
        
        self.batch_size = 32
        self.learning_rate = 0.0001
        self.train_epochs = 10
        
        self.task_name = 'anomaly_detection'
        self.model_name = 'GPT4TS'

class TimeSeriesDataset(Dataset):
    def __init__(self, data, labels, seq_len, step=None):
        self.data = data
        self.labels = labels
        self.seq_len = seq_len
        self.step = step or seq_len // 4  
        
        self.samples = []
        self.sample_labels = []
        
        for i in range(0, len(data) - seq_len + 1, self.step):
            window = data[i:i + seq_len]
            window_labels = labels[i:i + seq_len] if labels is not None else None
            self.samples.append(window)
            if window_labels is not None:
                self.sample_labels.append(int(np.any(window_labels)))
            
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = torch.FloatTensor(self.samples[idx])
        if self.sample_labels:
            label = torch.LongTensor([self.sample_labels[idx]])
            return sample, label
        return sample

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

def create_model(configs, GPT4TS_class=None):
    if GPT4TS_class is not None:
        try:
            model = GPT4TS_class(configs)
            print("使用原始GPT4TS模型")
            return model
        except Exception as e:
            print(f"原始GPT4TS失败: {e}")
    print("使用简化GPT4TS模型")
    return SimplifiedGPT4TS(configs)

def train_model(model, train_loader, configs, device):
    """训练模型"""
    model.train()
    model = model.to(device)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=configs.learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.9)
    
    print(f"开始训练 {configs.train_epochs} epochs...")
    for epoch in range(configs.train_epochs):
        epoch_loss = 0.0
        n_batches = 0
        for batch_data in train_loader:
            if isinstance(batch_data, (list, tuple)):
                batch_x = batch_data[0].to(device)
            else:
                batch_x = batch_data.to(device)
            optimizer.zero_grad()
            try:
                reconstructed = model(batch_x)
            except Exception:
                try:
                    reconstructed = model(batch_x, None, None, None)
                except:
                    reconstructed = model.forward(batch_x)
            loss = criterion(reconstructed, batch_x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        avg_loss = epoch_loss / n_batches if n_batches > 0 else 0
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{configs.train_epochs}, Loss: {avg_loss:.6f}, LR: {scheduler.get_last_lr()[0]:.6f}")
    print("训练完成")
    return model

def detect_anomalies(model, test_loader, device):
    model.eval()
    all_scores = []
    all_labels = []
    with torch.no_grad():
        for i, batch_data in enumerate(test_loader):
            if isinstance(batch_data, (list, tuple)):
                batch_x, batch_labels = batch_data[0].to(device), batch_data[1]
                all_labels.extend(batch_labels.cpu().numpy().flatten())
            else:
                batch_x = batch_data.to(device)
            try:
                reconstructed = model(batch_x)
            except:
                try:
                    reconstructed = model(batch_x, None, None, None)
                except:
                    reconstructed = model.forward(batch_x)
            reconstruction_errors = torch.mean((batch_x - reconstructed) ** 2, dim=(1, 2))
            all_scores.extend(reconstruction_errors.cpu().numpy())
            if (i + 1) % 10 == 0:
                print(f"  处理进度: {i+1}/{len(test_loader)}")
    return np.array(all_scores), np.array(all_labels) if all_labels else None

def pointwise_anomaly_scores(model, data, device, seq_len=96, step=24):
    model.eval()
    n_timesteps, n_features = data.shape
    point_scores = np.zeros(n_timesteps)
    point_counts = np.zeros(n_timesteps)
    with torch.no_grad():
        for start in range(0, n_timesteps - seq_len + 1, step):
            end = start + seq_len
            window = data[start:end]
            window_tensor = torch.FloatTensor(window).unsqueeze(0).to(device)
            try:
                reconstructed = model(window_tensor)
            except:
                try:
                    reconstructed = model(window_tensor, None, None, None)
                except:
                    reconstructed = model.forward(window_tensor)
            errors = torch.mean((window_tensor - reconstructed) ** 2, dim=2).squeeze().cpu().numpy()
            point_scores[start:end] += errors
            point_counts[start:end] += 1
    point_scores = point_scores / (point_counts + 1e-8)
    return point_scores

def run_onefitsall_anomaly_detection(data_path, subset_id, seq_len=96,
                                     batch_size_override=None,
                                     train_epochs_override=None,
                                     feature_dim_override=None,
                                     device_arg="auto", cuda_id=0):
    print(f"\n{'='*60}")
    print(f"One Fits All 异常检测 - Subset {subset_id}")
    print(f"{'='*60}")
    
    GPT4TS_class = import_onefitsall_models()
    train_df, test_df, labels_df = load_data(data_path, subset_id)
    print(f"数据形状: Train {train_df.shape}, Test {test_df.shape}")

    if feature_dim_override is not None:
        d = int(feature_dim_override)
        d = max(1, min(d, train_df.shape[1]))
        train_df = train_df.iloc[:, :d]
        test_df  = test_df.iloc[:,  :d]
        print(f"使用前 {d} 维特征")

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_df.values)
    test_scaled = scaler.transform(test_df.values)
    labels = labels_df.values.flatten()
    
    configs = OneForAllConfig(enc_in=train_df.shape[1], seq_len=seq_len)

    if batch_size_override is not None:
        configs.batch_size = int(batch_size_override)
    if train_epochs_override is not None:
        configs.train_epochs = int(train_epochs_override)

    if device_arg == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    elif device_arg == 'cuda':
        if torch.cuda.is_available():
            os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_id)
            device = torch.device('cuda')
        else:
            print("⚠️ 指定了 cuda 但不可用，退回 CPU")
            device = torch.device('cpu')
    else:
        device = torch.device('cpu')
    print(f"使用设备: {device}")
    
    model = create_model(configs, GPT4TS_class)
    
    train_dataset = TimeSeriesDataset(train_scaled, None, seq_len)
    test_dataset = TimeSeriesDataset(test_scaled, labels, seq_len, step=seq_len//4)
    
    train_loader = DataLoader(train_dataset, batch_size=configs.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=configs.batch_size, shuffle=False)
    
    print(f"训练集: {len(train_dataset)} 个窗口")
    print(f"测试集: {len(test_dataset)} 个窗口")
    
    model = train_model(model, train_loader, configs, device)
    window_scores, window_labels = detect_anomalies(model, test_loader, device)
    
    print("计算逐点异常分数...")
    point_scores = pointwise_anomaly_scores(model, test_scaled, device, seq_len, seq_len//4)
    
    if window_labels is not None and len(window_labels) > 0:
        threshold_window = np.percentile(window_scores, 95)
        predictions_window = (window_scores > threshold_window).astype(int)
        precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
            window_labels, predictions_window, average='binary', zero_division=0
        )
        try:
            auc_w = roc_auc_score(window_labels, window_scores)
        except:
            auc_w = 0.5
        print(f"\n窗口级别结果:")
        print(f"Precision: {precision_w:.4f}, Recall: {recall_w:.4f}, F1: {f1_w:.4f}, AUC: {auc_w:.4f}")
    
    threshold_point = np.percentile(point_scores, 95)
    predictions_point = (point_scores > threshold_point).astype(int)
    precision_p, recall_p, f1_p, _ = precision_recall_fscore_support(
        labels, predictions_point, average='binary', zero_division=0
    )
    try:
        auc_p = roc_auc_score(labels, point_scores)
    except:
        auc_p = 0.5
    
    print(f"\nOne Fits All 逐点结果 (Subset {subset_id}):")
    print(f"Precision: {precision_p:.4f}")
    print(f"Recall: {recall_p:.4f}")
    print(f"F1-Score: {f1_p:.4f}")
    print(f"AUC: {auc_p:.4f}")
    
    return {
        'subset_id': subset_id,
        'precision': precision_p,
        'recall': recall_p,
        'f1': f1_p,
        'auc': auc_p,
        'threshold': threshold_point,
        'anomaly_scores': point_scores,
        'predictions': predictions_point
    }

def main():
    parser = argparse.ArgumentParser(description='One Fits All Anomaly Detection (hyperparam via CLI)')
    parser.add_argument('--data_path', type=str, required=True, help='Path to CSV data files')
    parser.add_argument('--subset_ids', type=str, default='0,1', help='Subset IDs to process')
    parser.add_argument('--seq_len', type=int, default=96, help='Sequence length')
    parser.add_argument('--output_dir', type=str, default='./onefitsall_results', help='Output directory')
    parser.add_argument('--batch_size', type=int, default=None, help='Override batch size')
    parser.add_argument('--train_epochs', type=int, default=None, help='Override training epochs')
    parser.add_argument('--feature_dim', type=int, default=None, help='Use first d features (None=all)')
    parser.add_argument('--device', type=str, default='auto', choices=['auto','cpu','cuda'], help='Device preference')
    parser.add_argument('--cuda_id', type=int, default=0, help='CUDA device id when device=cuda')

    args = parser.parse_args()
    
    print(f"One Fits All 异常检测")
    print(f"数据路径: {args.data_path}")
    print(f"序列长度: {args.seq_len}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    subset_ids = [int(x.strip()) for x in args.subset_ids.split(',')]
    all_results = []
    
    for subset_id in subset_ids:
        try:
            result = run_onefitsall_anomaly_detection(
                data_path=args.data_path,
                subset_id=subset_id,
                seq_len=args.seq_len,
                batch_size_override=args.batch_size,
                train_epochs_override=args.train_epochs,
                feature_dim_override=args.feature_dim,
                device_arg=args.device,
                cuda_id=args.cuda_id
            )
            if result:
                all_results.append(result)
                np.save(f"{args.output_dir}/onefitsall_scores_subset_{subset_id}.npy", result['anomaly_scores'])
                np.save(f"{args.output_dir}/onefitsall_predictions_subset_{subset_id}.npy", result['predictions'])
        except Exception as e:
            print(f"Error processing subset {subset_id}: {e}")
            import traceback; traceback.print_exc()
            continue
    
    if all_results:
        print(f"\n{'='*80}")
        print("One Fits All 异常检测汇总")
        print(f"{'='*80}")
        results_df = pd.DataFrame(all_results)
        print(results_df[['subset_id', 'precision', 'recall', 'f1', 'auc']].to_string(index=False, float_format='%.4f'))
        results_df.to_csv(f"{args.output_dir}/onefitsall_results.csv", index=False)
        print(f"\nResults saved to {args.output_dir}/")
        avg_metrics = results_df[['precision', 'recall', 'f1', 'auc']].mean()
        print(f"\n平均性能:")
        for metric, value in avg_metrics.items():
            print(f"{metric.upper()}: {value:.4f}")
        print(f"\n最佳F1分数: {results_df['f1'].max():.4f}")
        print("One Fits All异常检测完成")
    else:
        print("No results generated!")

if __name__ == "__main__":
    main()
