import numpy as np
from tabulate import tabulate

def inspect_embeddings(path):
    data = np.load(path, allow_pickle=True).item()
    
    print(f"\n{'='*40}")
    print(f"成功加载 {len(data)} 个术语向量")
    print(f"向量维度：{next(iter(data.values())).shape}")
    print(f"示例术语：{list(data.keys())[:5]}")
    
    table = []
    for i, (term, vec) in enumerate(data.items()):
        table.append([term, vec.shape, f"{np.linalg.norm(vec):.4f}", vec[:5]])
    print("\n详细样例：")
    print(tabulate(table, 
                 headers=["术语", "形状", "L2范数", "前5维值"],
                 tablefmt="grid"))
    
if __name__ == "__main__":
    inspect_embeddings("/root/wyf/xf_embeddings0510.npy")