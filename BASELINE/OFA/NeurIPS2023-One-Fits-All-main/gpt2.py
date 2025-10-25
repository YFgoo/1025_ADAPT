# download_gpt2.py

from huggingface_hub import snapshot_download
import os

# 设置保存路径（你可以根据需要改成绝对路径，比如 D:/models/gpt2）
save_dir = "/home/wangyifei/250809/xf_baseline/OFA/NeurIPS2023-One-Fits-All-main/local_gpt2"

# 下载 GPT-2 模型
print("🚀 开始下载 GPT-2 模型...")
local_dir = snapshot_download(
    repo_id="gpt2",
    cache_dir=save_dir,
    local_dir=save_dir,
    local_dir_use_symlinks=False,  # 避免在 Windows 上使用 symlink
    resume_download=True           # 如果之前部分下载失败，可以断点续传
)

print("✅ 模型下载完成！保存路径如下：")
print(local_dir)

# 展示部分文件验证
print("\n📂 示例内容预览：")
for root, dirs, files in os.walk(local_dir):
    for file in files:
        print(" -", os.path.join(root, file))
    break  # 只展示第一层文件
