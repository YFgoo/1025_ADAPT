import numpy as np
import pickle
import os

# npy 文件路径
data_dir = "/home/wangyifei/weather_baseline2508/dataset"

# 子集数量
subset_num = 6

# 输出目录
output_dir = "/home/wangyifei/weather_baseline2508/converted"
os.makedirs(output_dir, exist_ok=True)

for i in range(subset_num):
    # 文件名
    train_file = os.path.join(data_dir, f"subset_{i}_train.npy")
    val_file = os.path.join(data_dir, f"subset_{i}_val.npy")
    test_file = os.path.join(data_dir, f"subset_{i}_test.npy")
    train_label_file = os.path.join(data_dir, f"subset_{i}_train_labels.npy")
    val_label_file = os.path.join(data_dir, f"subset_{i}_val_labels.npy")
    test_label_file = os.path.join(data_dir, f"subset_{i}_test_labels.npy")

    # 读取
    train_data = np.load(train_file)
    val_data = np.load(val_file)
    test_data = np.load(test_file)
    train_labels = np.load(train_label_file)
    val_labels = np.load(val_label_file)
    test_labels = np.load(test_label_file)

    merged_train = np.concatenate([train_data, val_data], axis=0)

    # 转 CSV
    csv_dir = os.path.join(output_dir, "csv_subsets")
    os.makedirs(csv_dir, exist_ok=True)
    np.savetxt(os.path.join(csv_dir, f"subset_{i}_train.csv"), merged_train, delimiter=",")
    np.savetxt(os.path.join(csv_dir, f"subset_{i}_test.csv"), test_data, delimiter=",")
    np.savetxt(os.path.join(csv_dir, f"subset_{i}_test_labels.csv"), test_labels, delimiter=",")

    pkl_dir = os.path.join(output_dir, "pkl_subsets")
    os.makedirs(pkl_dir, exist_ok=True)
    omni_dict = {
        "train": merged_train,
        "test": test_data,
        "test_labels": test_labels
    }
    with open(os.path.join(pkl_dir, f"subset_{i}.pkl"), "wb") as f:
        pickle.dump(omni_dict, f)

    mscred_dir = os.path.join(output_dir, "mscred_subsets")
    os.makedirs(mscred_dir, exist_ok=True)
    # MSCRED 一般只需要 train + test，且 shape 保持 (time_steps, features)
    np.save(os.path.join(mscred_dir, f"subset_{i}_train.npy"), merged_train)
    np.save(os.path.join(mscred_dir, f"subset_{i}_test.npy"), test_data)
    np.save(os.path.join(mscred_dir, f"subset_{i}_test_labels.npy"), test_labels)

    print(f"子集 {i} 转换完成")

print("所有子集转换完成！")
