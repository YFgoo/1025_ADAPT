# -*- coding: utf-8 -*-

import argparse
import os
import time
import numpy as np
import pandas as pd
from AutoFormerA import trans
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, f1_score

try:
    import psutil
except Exception:
    psutil = None


def safe_read_csv(path):
    arr = pd.read_csv(path, header=None).to_numpy(dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1e6, neginf=-1e6).astype(np.float32)
    return arr


def load_dataset_from_csv(subset_dir):
    train = safe_read_csv(os.path.join(subset_dir, "train.csv"))
    test  = safe_read_csv(os.path.join(subset_dir, "test.csv"))
    labels_raw = pd.read_csv(os.path.join(subset_dir, "test_label.csv"), header=None).to_numpy().reshape(-1)
    labels = (labels_raw != 0).astype(np.int32)
    return train, test, labels


def compute_best_prf1_from_scores(scores_raw, labels_raw):
    scores = np.asarray(scores_raw, dtype=float).reshape(-1)
    labels = np.asarray(labels_raw, dtype=bool).reshape(-1)

    L = min(len(scores), len(labels))
    scores = scores[:L]
    labels = labels[:L]

    try:
        precision_arr, recall_arr, thresholds = precision_recall_curve(labels, scores)
        if thresholds.size > 0:
            f1_arr = (2 * precision_arr[1:] * recall_arr[1:]) / np.maximum(precision_arr[1:] + recall_arr[1:], 1e-12)
            best_idx = int(np.nanargmax(f1_arr))
            best_thresh = float(thresholds[best_idx])
        else:
            best_thresh = float(np.percentile(scores, 95))
    except Exception:
        best_thresh = float(np.percentile(scores, 95))

    preds = (scores >= best_thresh)
    p = precision_score(labels, preds, zero_division=0)
    r = recall_score(labels, preds, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)
    return p, r, f1, best_thresh, scores.shape[0]


def measure_overhead(func, *args, **kwargs):
    mem_before = None
    if psutil is not None:
        try:
            mem_before = psutil.Process(os.getpid()).memory_info().rss
        except Exception:
            mem_before = None

    t0 = time.time()
    out = func(*args, **kwargs)
    t1 = time.time()

    mem_after = None
    if psutil is not None:
        try:
            mem_after = psutil.Process(os.getpid()).memory_info().rss
        except Exception:
            mem_after = None

    elapsed = t1 - t0
    if mem_before is not None and mem_after is not None:
        mem_delta_mb = max(0.0, (mem_after - mem_before) / (1024 * 1024))
    else:
        mem_delta_mb = None
    return out, elapsed, mem_delta_mb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--tlen", type=int, default=100)
    ap.add_argument("--plen", type=int, default=5)
    ap.add_argument("--ndim", type=int, default=None)           # 不填则自动从数据推断
    ap.add_argument("--e_layers", type=int, default=2)
    ap.add_argument("--d_layers", type=int, default=2)
    ap.add_argument("--shuffle", action="store_true")        
    ap.add_argument("--device", type=str, default=None, choices=["cpu", "cuda", None])
    ap.add_argument("--model_path", type=str, default="AutFModelCPUFilter.pth")
    ap.add_argument("--early_stop", type=int, default=3)

    ap.add_argument("--data_root", type=str, required=True,
                    help="csv_subsets 的上层目录，例如 ./converted/csv_subsets")
    ap.add_argument("--subsets", type=str, default="0,1,2,3,4,5",
                    help="要跑的子集编号，逗号分隔，如 0,1,2；会拼成 subset_{k}")
    ap.add_argument("--out_csv", type=str, default="./results/metrics_autoformerA.csv",
                    help="输出指标 CSV 路径")
    ap.add_argument("--save-diffs", action="store_true",
                    help="若给定，则保存每个子集的 diffs 到 ./results/")
    args = ap.parse_args()

    os.makedirs("./results", exist_ok=True)

    subset_ids = [s.strip() for s in args.subsets.split(",") if s.strip() != ""]
    results = []

    for sid in subset_ids:
        subset_dir = os.path.join(args.data_root, f"subset_{sid}")
        print(f"\n加载数据子集：{subset_dir}")
        if not os.path.isdir(subset_dir):
            print(f"未找到目录：{subset_dir}，跳过")
            continue

        train, test, labels = load_dataset_from_csv(subset_dir)
        val = test.copy() 

        print(f"Train: {train.shape} | Test: {test.shape} | Labels: {labels.shape}")

        (diffs,), elapsed_s, mem_mb = measure_overhead(
            lambda a, b, c, d: (trans(
                a, b, c, d,
                tLen=args.tlen,
                pLen=args.plen,
                batch_size=args.batch_size,
                epochs=args.epochs,
                lr=args.lr,
                num_workers=args.num_workers,
                ndim=(args.ndim if args.ndim is not None else a.shape[-1]),
                e_layers=args.e_layers,
                d_layers=args.d_layers,
                shuffle=args.shuffle,
                modelPath=args.model_path,
                device_str=args.device,
                early_stop_patience=args.early_stop,
            ),),
            train, test, val, labels
        )

        diffs = np.asarray(diffs).reshape(-1).astype(np.float32)

        p, r, f1, thr, eff_len = compute_best_prf1_from_scores(diffs, labels)

        if args.save_diffs:
            np.save(f"./results/diffs_autoformer_subset_{sid}.npy", diffs)

        row = {
            "subset": f"subset_{sid}",
            "precision": float(p),
            "recall": float(r),
            "f1": float(f1),
            "best_threshold": float(thr),
            "effective_len": int(eff_len),
            "inference_time_s": round(float(elapsed_s), 6),
            "memory_overhead_mb": (round(float(mem_mb), 2) if mem_mb is not None else None),
        }
        print(f"subset_{sid} 结果：P={row['precision']:.4f} R={row['recall']:.4f} F1={row['f1']:.4f} "
              f"(N={row['effective_len']}, thr={row['best_threshold']:.6g}, "
              f"time={row['inference_time_s']}s, mem={row['memory_overhead_mb']})")
        results.append(row)

    df = pd.DataFrame(results,
                      columns=["subset", "precision", "recall", "f1",
                               "best_threshold", "effective_len",
                               "inference_time_s", "memory_overhead_mb"])

    if len(df) > 0:
        avg_row = {
            "subset": "Average",
            "precision": df["precision"].mean(),
            "recall": df["recall"].mean(),
            "f1": df["f1"].mean(),
            "best_threshold": np.nan,         
            "effective_len": int(df["effective_len"].mean()),
            "inference_time_s": df["inference_time_s"].mean(),
            "memory_overhead_mb": (df["memory_overhead_mb"].mean()
                                   if df["memory_overhead_mb"].notna().any() else np.nan),
        }
        df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)

    df.to_csv(args.out_csv, index=False)
    print(f"\n指标已保存到: {args.out_csv}")


if __name__ == "__main__":
    main()
