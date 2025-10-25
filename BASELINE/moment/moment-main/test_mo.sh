# 强制使用CPU运行MOMENT
CUDA_VISIBLE_DEVICES="" python -c "
import torch
import warnings
warnings.filterwarnings('ignore')

from momentfm import MOMENTPipeline
from transformers import T5Config

print('🧪 CPU模式测试MOMENT...')

# 创建config和模型
config = T5Config.from_pretrained('AutonLab/MOMENT-1-large')
model = MOMENTPipeline(config, model_kwargs={'task_name': 'reconstruction'})
model.init()

# 强制使用CPU
device = torch.device('cpu')
model = model.to(device).eval()
print(f'✅ 使用设备: {device}')

# 测试数据
test_data = torch.randn(1, 10, 512).to(device)
print(f'✅ 测试数据: {test_data.shape}')

# 前向传播
with torch.no_grad():
    output = model(x_enc=test_data)
    print(f'✅ 前向传播成功!')
    print(f'✅ 重构形状: {output.reconstruction.shape}')
    mse = torch.mean((test_data - output.reconstruction) ** 2)
    print(f'✅ 重构误差: {mse.item():.6f}')

print('🎉 MOMENT在CPU上完美工作!')
"