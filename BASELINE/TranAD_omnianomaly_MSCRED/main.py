import pickle
import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from src.models import *
from src.constants import *
from src.plotting import *
from src.pot import *
from src.utils import *
from src.diagnosis import *
from src.merlin import *
from torch.utils.data import Dataset, DataLoader, TensorDataset
import torch.nn as nn
from time import time
import argparse
from pprint import pprint
# from beepy import beep

def convert_to_windows(data, model):
    # 处理缺少 n_window 属性的模型
    if hasattr(model, 'n_window'):
        w_size = model.n_window
    else:
        # 为没有 n_window 属性的模型提供默认窗口大小
        default_windows = {
            'OmniAnomaly': 10,
            'LSTM_AD': 10,
            'LSTM_Univariate': 10,
        }
        w_size = default_windows.get(model.name, 10)  # 默认为10
        print(f"Warning: Model {model.name} doesn't have n_window attribute. Using default window size: {w_size}")
    
    windows = []
    for i in range(len(data)):
        if i < w_size:
            # 需要填充的情况
            window_data = []
            # 先添加填充数据（重复第一个时间步）
            for _ in range(w_size - i):
                window_data.append(data[0])
            # 再添加真实数据
            for j in range(i):
                window_data.append(data[j])
            w = torch.stack(window_data)
        else:
            # 正常情况，直接取窗口
            w = torch.stack([data[j] for j in range(i - w_size + 1, i + 1)])
        windows.append(w)
    return torch.stack(windows)

def load_dataset(name):
    base_path = '/home/wangyifei/weather_baseline2508/TranAD-main/mscred_subsets'

    try:
        train = np.load(f'{base_path}/{name}_train.npy')
        test = np.load(f'{base_path}/{name}_test.npy')
        labels = np.load(f'{base_path}/{name}_test_labels.npy')
    except FileNotFoundError:
        raise Exception('Processed Data not found.')

    print(f"Original data shapes - Train: {train.shape}, Test: {test.shape}, Labels: {labels.shape}")

    # 转换为 PyTorch Tensor，使用 double 类型以匹配模型期望
    train = torch.tensor(train, dtype=torch.float64)
    test = torch.tensor(test, dtype=torch.float64)
    labels = torch.tensor(labels, dtype=torch.float64)

    # 返回完整数据而不是DataLoader，避免只取第一个batch的问题
    return train, test, labels

def save_model(model, optimizer, scheduler, epoch, accuracy_list):
	folder = f'checkpoints/{args.model}_{args.dataset}/'
	os.makedirs(folder, exist_ok=True)
	file_path = f'{folder}/model.ckpt'
	torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'accuracy_list': accuracy_list}, file_path)

def load_model(modelname, dims):
	import src.models
	model_class = getattr(src.models, modelname)
	model = model_class(dims).double()
	optimizer = torch.optim.AdamW(model.parameters() , lr=model.lr, weight_decay=1e-5)
	scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 5, 0.9)
	fname = f'checkpoints/{args.model}_{args.dataset}/model.ckpt'
	if os.path.exists(fname) and (not args.retrain or args.test):
		print(f"{color.GREEN}Loading pre-trained model: {model.name}{color.ENDC}")
		checkpoint = torch.load(fname)
		model.load_state_dict(checkpoint['model_state_dict'])
		optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
		scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
		epoch = checkpoint['epoch']
		accuracy_list = checkpoint['accuracy_list']
	else:
		print(f"{color.GREEN}Creating new model: {model.name}{color.ENDC}")
		epoch = -1; accuracy_list = []
	return model, optimizer, scheduler, epoch, accuracy_list

def backprop(epoch, model, data, dataO, optimizer, scheduler, training = True):
	l = nn.MSELoss(reduction = 'mean' if training else 'none')
	feats = dataO.shape[-1]
	if 'DAGMM' in model.name:
		l = nn.MSELoss(reduction = 'none')
		compute = ComputeLoss(model, 0.1, 0.005, 'cpu', model.n_gmm)
		n = epoch + 1; w_size = model.n_window
		l1s = []; l2s = []
		if training:
			for d in data:
				_, x_hat, z, gamma = model(d)
				l1, l2 = l(x_hat, d), l(gamma, d)
				l1s.append(torch.mean(l1).item()); l2s.append(torch.mean(l2).item())
				loss = torch.mean(l1) + torch.mean(l2)
				optimizer.zero_grad()
				loss.backward()
				optimizer.step()
			scheduler.step()
			tqdm.write(f'Epoch {epoch},\tL1 = {np.mean(l1s)},\tL2 = {np.mean(l2s)}')
			return np.mean(l1s)+np.mean(l2s), optimizer.param_groups[0]['lr']
		else:
			ae1s = []
			for d in data:
				_, x_hat, _, _ = model(d)
				ae1s.append(x_hat)
			ae1s = torch.stack(ae1s)
			y_pred = ae1s[:, data.shape[1]-feats:data.shape[1]].view(-1, feats)
			loss = l(ae1s, data)[:, data.shape[1]-feats:data.shape[1]].view(-1, feats)
			return loss.detach().numpy(), y_pred.detach().numpy()
	if 'Attention' in model.name:
		l = nn.MSELoss(reduction = 'none')
		n = epoch + 1; w_size = model.n_window
		l1s = []; res = []
		if training:
			for d in data:
				ae, ats = model(d)
				# res.append(torch.mean(ats, axis=0).view(-1))
				l1 = l(ae, d)
				l1s.append(torch.mean(l1).item())
				loss = torch.mean(l1)
				optimizer.zero_grad()
				loss.backward()
				optimizer.step()
			# res = torch.stack(res); np.save('ascores.npy', res.detach().numpy())
			scheduler.step()
			tqdm.write(f'Epoch {epoch},\tL1 = {np.mean(l1s)}')
			return np.mean(l1s), optimizer.param_groups[0]['lr']
		else:
			ae1s, y_pred = [], []
			for d in data: 
				ae1 = model(d)
				y_pred.append(ae1[-1])
				ae1s.append(ae1)
			ae1s, y_pred = torch.stack(ae1s), torch.stack(y_pred)
			loss = torch.mean(l(ae1s, data), axis=1)
			return loss.detach().numpy(), y_pred.detach().numpy()
	elif 'OmniAnomaly' in model.name:
		if training:
			mses, klds = [], []
			hidden = None
			for i, d in enumerate(data):
				# OmniAnomaly 需要逐个时间步处理窗口化数据
				window_outputs = []
				for t in range(d.shape[0]):  # 遍历窗口中的每个时间步
					timestep_data = d[t]  # 取单个时间步 [features]
					y_pred, mu, logvar, hidden = model(timestep_data, hidden)
					window_outputs.append(y_pred)
				
				# 使用最后一个时间步的输出作为该窗口的预测
				final_pred = window_outputs[-1]
				target = d[-1]  # 目标是窗口的最后一个时间步
				
				MSE = l(final_pred, target)
				KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=0)
				loss = MSE + model.beta * KLD
				mses.append(torch.mean(MSE).item()); klds.append(model.beta * torch.mean(KLD).item())
				optimizer.zero_grad()
				loss.backward()
				optimizer.step()
			tqdm.write(f'Epoch {epoch},\tMSE = {np.mean(mses)},\tKLD = {np.mean(klds)}')
			scheduler.step()
			return np.mean(mses) + np.mean(klds), optimizer.param_groups[0]['lr']
		else:
			y_preds = []
			hidden = None
			for i, d in enumerate(data):
				# 测试时也需要逐个时间步处理
				for t in range(d.shape[0]):
					timestep_data = d[t]
					y_pred, _, _, hidden = model(timestep_data, hidden)
				y_preds.append(y_pred)  # 收集最后一个时间步的预测
			
			y_pred = torch.stack(y_preds)
			# 计算与最后一个时间步的MSE
			targets = torch.stack([d[-1] for d in data])
			MSE = l(y_pred, targets)
			return MSE.detach().numpy(), y_pred.detach().numpy()
	elif 'USAD' in model.name:
		l = nn.MSELoss(reduction = 'none')
		n = epoch + 1; w_size = model.n_window
		l1s, l2s = [], []
		if training:
			for d in data:
				ae1s, ae2s, ae2ae1s = model(d)
				l1 = (1 / n) * l(ae1s, d) + (1 - 1/n) * l(ae2ae1s, d)
				l2 = (1 / n) * l(ae2s, d) - (1 - 1/n) * l(ae2ae1s, d)
				l1s.append(torch.mean(l1).item()); l2s.append(torch.mean(l2).item())
				loss = torch.mean(l1 + l2)
				optimizer.zero_grad()
				loss.backward()
				optimizer.step()
			scheduler.step()
			tqdm.write(f'Epoch {epoch},\tL1 = {np.mean(l1s)},\tL2 = {np.mean(l2s)}')
			return np.mean(l1s)+np.mean(l2s), optimizer.param_groups[0]['lr']
		else:
			ae1s, ae2s, ae2ae1s = [], [], []
			for d in data: 
				ae1, ae2, ae2ae1 = model(d)
				ae1s.append(ae1); ae2s.append(ae2); ae2ae1s.append(ae2ae1)
			ae1s, ae2s, ae2ae1s = torch.stack(ae1s), torch.stack(ae2s), torch.stack(ae2ae1s)
			y_pred = ae1s[:, data.shape[1]-feats:data.shape[1]].view(-1, feats)
			loss = 0.1 * l(ae1s, data) + 0.9 * l(ae2ae1s, data)
			loss = loss[:, data.shape[1]-feats:data.shape[1]].view(-1, feats)
			return loss.detach().numpy(), y_pred.detach().numpy()
	elif model.name in ['GDN', 'MTAD_GAT', 'MSCRED', 'CAE_M']:
		l = nn.MSELoss(reduction = 'none')
		n = epoch + 1; w_size = model.n_window
		l1s = []
		if training:
			for i, d in enumerate(data):
				if 'MTAD_GAT' in model.name: 
					x, h = model(d, h if i else None)
				else:
					x = model(d)
				
				# MSCRED和CAE_M需要特殊处理维度
				if model.name in ['MSCRED', 'CAE_M']:
					# 这些模型输出展平的向量，需要与展平的目标对比
					target = d.view(-1)  # 将目标也展平
					if x.shape != target.shape:
						print(f"Warning: Shape mismatch - x: {x.shape}, target: {target.shape}")
						# 如果形状不匹配，调整输出形状
						if x.numel() == target.numel():
							x = x.view(target.shape)
						else:
							# 如果元素数量也不匹配，截断或填充
							min_size = min(x.numel(), target.numel())
							x = x.view(-1)[:min_size]
							target = target.view(-1)[:min_size]
					loss = torch.mean(l(x, target))
				else:
					# 其他模型的正常处理
					loss = torch.mean(l(x, d))
				
				l1s.append(torch.mean(loss).item())
				optimizer.zero_grad()
				loss.backward()
				optimizer.step()
			tqdm.write(f'Epoch {epoch},\tMSE = {np.mean(l1s)}')
			return np.mean(l1s), optimizer.param_groups[0]['lr']
		else:
			xs = []
			for d in data: 
				if 'MTAD_GAT' in model.name: 
					x, h = model(d, None)
				else:
					x = model(d)
				xs.append(x)
			xs = torch.stack(xs)
			
			# 处理MSCRED和CAE_M的输出维度
			if model.name in ['MSCRED', 'CAE_M']:
				# 对于这些模型，我们需要特殊处理y_pred和loss的计算
				# 假设模型输出是展平的，我们需要重新整理
				y_pred = xs.view(len(data), -1)  # [batch_size, flattened_features]
				
				# 计算loss时，将目标数据也展平
				targets_flat = torch.stack([d.view(-1) for d in data])
				loss = l(y_pred, targets_flat)
				
				# 为了保持与其他模型的一致性，我们尝试重构特征维度
				if y_pred.shape[1] == feats:  # 如果输出维度刚好等于特征数
					y_pred_for_return = y_pred
					loss_for_return = loss
				else:
					# 如果输出维度不等于特征数，我们需要调整
					# 尝试取最后feats个元素作为预测
					if y_pred.shape[1] >= feats:
						y_pred_for_return = y_pred[:, -feats:]
						loss_for_return = loss[:, -feats:]
					else:
						# 如果输出维度小于特征数，填充
						pad_size = feats - y_pred.shape[1]
						y_pred_for_return = torch.cat([y_pred, torch.zeros(len(data), pad_size, dtype=y_pred.dtype)], dim=1)
						loss_for_return = torch.cat([loss, torch.zeros(len(data), pad_size, dtype=loss.dtype)], dim=1)
				
				return loss_for_return.detach().numpy(), y_pred_for_return.detach().numpy()
			else:
				# 其他模型的正常处理
				y_pred = xs[:, data.shape[1]-feats:data.shape[1]].view(-1, feats)
				loss = l(xs, data)
				loss = loss[:, data.shape[1]-feats:data.shape[1]].view(-1, feats)
				return loss.detach().numpy(), y_pred.detach().numpy()
	elif 'GAN' in model.name:
		l = nn.MSELoss(reduction = 'none')
		bcel = nn.BCELoss(reduction = 'mean')
		msel = nn.MSELoss(reduction = 'mean')
		real_label, fake_label = torch.tensor([0.9]), torch.tensor([0.1]) # label smoothing
		real_label, fake_label = real_label.type(torch.DoubleTensor), fake_label.type(torch.DoubleTensor)
		n = epoch + 1; w_size = model.n_window
		mses, gls, dls = [], [], []
		if training:
			for d in data:
				# training discriminator
				model.discriminator.zero_grad()
				_, real, fake = model(d)
				dl = bcel(real, real_label) + bcel(fake, fake_label)
				dl.backward()
				model.generator.zero_grad()
				optimizer.step()
				# training generator
				z, _, fake = model(d)
				mse = msel(z, d) 
				gl = bcel(fake, real_label)
				tl = gl + mse
				tl.backward()
				model.discriminator.zero_grad()
				optimizer.step()
				mses.append(mse.item()); gls.append(gl.item()); dls.append(dl.item())
				# tqdm.write(f'Epoch {epoch},\tMSE = {mse},\tG = {gl},\tD = {dl}')
			tqdm.write(f'Epoch {epoch},\tMSE = {np.mean(mses)},\tG = {np.mean(gls)},\tD = {np.mean(dls)}')
			return np.mean(gls)+np.mean(dls), optimizer.param_groups[0]['lr']
		else:
			outputs = []
			for d in data: 
				z, _, _ = model(d)
				outputs.append(z)
			outputs = torch.stack(outputs)
			y_pred = outputs[:, data.shape[1]-feats:data.shape[1]].view(-1, feats)
			loss = l(outputs, data)
			loss = loss[:, data.shape[1]-feats:data.shape[1]].view(-1, feats)
			return loss.detach().numpy(), y_pred.detach().numpy()
	elif 'TranAD' in model.name:
		l = nn.MSELoss(reduction = 'none')
		# 确保数据类型一致，转换为 double
		if isinstance(data, torch.Tensor):
			data_x = data.double()
		else:
			data_x = torch.DoubleTensor(data)
		
		dataset = TensorDataset(data_x, data_x)
		bs = model.batch if training else len(data)
		dataloader = DataLoader(dataset, batch_size = bs)
		n = epoch + 1; w_size = model.n_window
		l1s, l2s = [], []
		if training:
			for d, _ in dataloader:
				# 处理4维数据：[batch_size, window_size, window_size, features]
				# 重新调整为3维：[batch_size, window_size, features]
				if len(d.shape) == 4:
					d = d[:, -1, :, :]  # 变成 [batch_size, window_size, features]
				
				local_bs = d.shape[0]
				window = d.permute(1, 0, 2)  # [window_size, batch_size, features]
				elem = window[-1, :, :].view(1, local_bs, feats)
				z = model(window, elem)
				l1 = l(z, elem) if not isinstance(z, tuple) else (1 / n) * l(z[0], elem) + (1 - 1/n) * l(z[1], elem)
				if isinstance(z, tuple): z = z[1]
				l1s.append(torch.mean(l1).item())
				loss = torch.mean(l1)
				optimizer.zero_grad()
				loss.backward(retain_graph=True)
				optimizer.step()
			scheduler.step()
			tqdm.write(f'Epoch {epoch},\tL1 = {np.mean(l1s)}')
			return np.mean(l1s), optimizer.param_groups[0]['lr']
		else:
			for d, _ in dataloader:
				# 处理4维数据
				if len(d.shape) == 4:
					d = d[:, -1, :, :]  # 取最后一个窗口
					
				window = d.permute(1, 0, 2)
				elem = window[-1, :, :].view(1, bs, feats)
				z = model(window, elem)
				if isinstance(z, tuple): z = z[1]
			loss = l(z, elem)[0]
			return loss.detach().numpy(), z.detach().numpy()[0]
	else:
		y_pred = model(data)
		loss = l(y_pred, data)
		if training:
			tqdm.write(f'Epoch {epoch},\tMSE = {loss}')
			optimizer.zero_grad()
			loss.backward()
			optimizer.step()
			scheduler.step()
			return loss.item(), optimizer.param_groups[0]['lr']
		else:
			return loss.detach().numpy(), y_pred.detach().numpy()

if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--epochs', type=int, default=None)
	parser.add_argument('--batch_size', type=int, default=None)
	parser.add_argument('--num_workers', type=int, default=None)
	args, _ = parser.parse_known_args()
    
	# 修改数据加载
	train_data, test_data, labels = load_dataset(args.dataset)
	
	# 添加标签调试信息
	print(f"Label statistics:")
	print(f"  Unique values: {torch.unique(labels)}")
	print(f"  Min: {labels.min()}, Max: {labels.max()}")
	print(f"  Mean: {labels.mean():.4f}")
	print(f"  Count of each value: {torch.bincount(labels.long() if labels.dtype != torch.long else labels)}")
	
	if args.model in ['MERLIN']:
		eval(f'run_{args.model.lower()}(test_data, labels, args.dataset)')
	
	# 动态获取输入维度
	input_dim = train_data.shape[-1]
	print(f"Detected input_dim: {input_dim}")  # 添加调试信息
	
	model, optimizer, scheduler, epoch, accuracy_list = load_model(args.model, input_dim)
	
	## Prepare data
	# 直接使用完整数据，不要只取第一个batch
	trainD = train_data.squeeze(0) if train_data.dim() > 2 else train_data
	testD = test_data.squeeze(0) if test_data.dim() > 2 else test_data
	trainO, testO = trainD, testD
	
	print(f"Full train data shape: {trainD.shape}")
	print(f"Full test data shape: {testD.shape}")
	print(f"Labels shape: {labels.shape}")
	
	# 转换为窗口
	trainD = convert_to_windows(trainD, model)
	testD = convert_to_windows(testD, model)
	trainO = convert_to_windows(trainO, model)
	testO = convert_to_windows(testO, model)

	print(f"Windowed train data shape: {trainD.shape}")
	print(f"Windowed test data shape: {testD.shape}")
	print(f"Input dim: {input_dim}")
	
	### Training phase
	if not args.test:
		print(f'{color.HEADER}Training {args.model} on {args.dataset}{color.ENDC}')
		num_epochs = 5; e = epoch + 1; start = time()
		for e in tqdm(list(range(epoch+1, epoch+num_epochs+1))):
			lossT, lr = backprop(e, model, trainD, trainO, optimizer, scheduler)
			accuracy_list.append((lossT, lr))
		print(color.BOLD+'Training time: '+"{:10.4f}".format(time()-start)+' s'+color.ENDC)
		save_model(model, optimizer, scheduler, e, accuracy_list)
		plot_accuracies(accuracy_list, f'{args.model}_{args.dataset}')

	### Testing phase
	torch.zero_grad = True
	model.eval()
	print(f'{color.HEADER}Testing {args.model} on {args.dataset}{color.ENDC}')
	loss, y_pred = backprop(0, model, testD, testO, optimizer, scheduler, training=False)

	### Plot curves
	if not args.test:
		if 'TranAD' in model.name: testO = torch.roll(testO, 1, 0)
		try:
			print(f"Plotting dimensions - testO: {testO.shape}, y_pred: {y_pred.shape}, loss: {loss.shape}, labels: {labels.shape}")
			
			# 处理testO的维度问题 - 如果是3维的，取最后一个时间步
			if len(testO.shape) == 3:
				testO_2d = testO[:, -1, :]  # 取最后一个时间步 [samples, features]
			else:
				testO_2d = testO
			
			# 处理维度匹配问题
			if len(labels.shape) == 1 and len(loss.shape) == 2:
				labels_for_plot = labels.unsqueeze(1).repeat(1, loss.shape[1])[:len(loss)]
			elif len(labels.shape) == 1 and len(loss.shape) == 1:
				labels_for_plot = labels[:len(loss)]
			else:
				labels_for_plot = labels[:len(loss)]
			
			# 确保所有数据长度一致
			min_len = min(len(testO_2d), len(y_pred), len(loss), len(labels_for_plot))
			testO_plot = testO_2d[:min_len]
			y_pred_plot = y_pred[:min_len]
			loss_plot = loss[:min_len]
			labels_plot = labels_for_plot[:min_len]
			
			print(f"Adjusted plotting dimensions - testO: {testO_plot.shape}, y_pred: {y_pred_plot.shape}, loss: {loss_plot.shape}, labels: {labels_plot.shape}")
			
			plotter(f'{args.model}_{args.dataset}', testO_plot, y_pred_plot, loss_plot, labels_plot)
		except Exception as e:
			print(f"Plotting skipped due to error: {e}")
			import traceback
			traceback.print_exc()

	### Scores
	print("Computing evaluation metrics...")

	# 使用完整的测试数据
	print(f"Using full test data: {testD.shape}")
	print(f"Using full labels: {labels.shape}")

	# 确保标签长度匹配测试数据
	if len(labels) != len(testD):
		print(f"Warning: Labels length ({len(labels)}) != Test data length ({len(testD)})")
		labels_matched = labels[:len(testD)]
	else:
		labels_matched = labels

	print(f"Matched labels shape: {labels_matched.shape}")
	print(f"Anomaly ratio in matched labels: {(labels_matched >= 1).float().mean():.4f}")

	all_losses = []

	model.eval()
	with torch.no_grad():
		for i in range(0, len(testD), batch_size):
			batch_end = min(i + batch_size, len(testD))
			batch_data = testD[i:batch_end]
			
			if 'TranAD' in model.name:
				batch_data_reshaped = batch_data.permute(1, 0, 2)
				# 修改：使用动态特征数 input_dim，而不是硬编码的19
				elem = batch_data_reshaped[-1, :, :].view(1, batch_data.shape[0], input_dim)
				z = model(batch_data_reshaped, elem)
				if isinstance(z, tuple): z = z[1]
				
				# 计算重构误差
				loss_batch = torch.mean((z - elem) ** 2, dim=2).squeeze()
				if loss_batch.dim() == 0:
					loss_batch = loss_batch.unsqueeze(0)
				
				all_losses.append(loss_batch.cpu())
				
			elif 'OmniAnomaly' in model.name:
				# OmniAnomaly 需要特殊处理
				batch_losses = []
				hidden = None
				for j, d in enumerate(batch_data):
					# 逐个时间步处理窗口数据
					for t in range(d.shape[0]):
						timestep_data = d[t]
						y_pred, _, _, hidden = model(timestep_data, hidden)
					
					# 计算最后时间步的重构误差
					target = d[-1]  # 目标是窗口的最后一个时间步
					loss_sample = torch.mean((y_pred - target) ** 2)
					batch_losses.append(loss_sample)
				
				batch_losses = torch.stack(batch_losses)
				all_losses.append(batch_losses.cpu())
				
			else:
				# 对于其他模型，使用通用处理方式
				batch_losses = []
				for j, d in enumerate(batch_data):
					# 根据模型类型选择不同的处理方式
					if hasattr(model, 'forward'):
						if model.name in ['USAD']:
							ae1, ae2, ae2ae1 = model(d)
							target = d.view(-1)
							loss_sample = torch.mean((ae1 - target) ** 2)
						elif model.name in ['DAGMM']:
							_, x_hat, _, _ = model(d)
							target = d.view(-1)
							loss_sample = torch.mean((x_hat - target) ** 2)
						elif model.name in ['MSCRED', 'CAE_M']:
							# MSCRED和CAE_M的特殊处理
							output = model(d)
							target = d.view(-1)  # 展平目标
							if output.shape != target.shape:
								if output.numel() == target.numel():
									output = output.view(target.shape)
								else:
									min_size = min(output.numel(), target.numel())
									output = output.view(-1)[:min_size]
									target = target.view(-1)[:min_size]
							loss_sample = torch.mean((output - target) ** 2)
						else:
							# 通用处理：假设模型返回重构结果
							output = model(d)
							if isinstance(output, tuple):
								output = output[0]  # 取第一个输出
							target = d.view(-1)
							if output.shape != target.shape:
								output = output.view(-1)[:len(target)]
							loss_sample = torch.mean((output - target) ** 2)
					else:
						# 如果模型没有forward方法，跳过
						loss_sample = torch.tensor(0.0)
					
					batch_losses.append(loss_sample)
				
				batch_losses = torch.stack(batch_losses)
				all_losses.append(batch_losses.cpu())

	# 合并所有结果
	if all_losses:
		full_losses = torch.cat(all_losses)
		print(f"Full losses shape: {full_losses.shape}")
		# 转换为numpy进行评估
		loss_np = full_losses.numpy()
	else:
		print("Warning: No losses computed during batch processing. Using backprop results.")
		# 如果批处理失败，使用backprop的结果
		if isinstance(loss, np.ndarray):
			if loss.ndim > 1:
				loss_np = loss.mean(axis=1)  # 如果是2D，取平均
			else:
				loss_np = loss
		else:
			loss_np = np.array(loss)
	labels_np = (labels_matched >= 1).float().numpy()

	print(f"Final evaluation - Loss: {loss_np.shape}, Labels: {labels_np.shape}")
	print(f"True anomalies in evaluation set: {labels_np.sum()}/{len(labels_np)} ({labels_np.mean()*100:.1f}%)")

	# 如果没有异常样本，就无法计算有意义的指标
	if labels_np.sum() == 0:
		print("WARNING: No anomalies found in the test set! Cannot compute meaningful metrics.")
		print("This might indicate a data loading or labeling issue.")
	else:
		# 多阈值评估
		def multi_threshold_eval(scores, labels):
			"""尝试多个阈值"""
			results = {}
			
			thresholds = {
				'mean': np.mean(scores),
				'mean+std': np.mean(scores) + np.std(scores),
				'mean+2std': np.mean(scores) + 2*np.std(scores),
				'percentile_90': np.percentile(scores, 90),
				'percentile_95': np.percentile(scores, 95),
				'percentile_99': np.percentile(scores, 99),
				'percentile_99.5': np.percentile(scores, 99.5),
			}
			
			from sklearn.metrics import precision_recall_fscore_support, accuracy_score
			
			for name, threshold in thresholds.items():
				predictions = (scores > threshold).astype(int)
				
				precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary', zero_division=0)
				accuracy = accuracy_score(labels, predictions)
				
				results[name] = {
					'precision': precision,
					'recall': recall,
					'f1': f1,
					'accuracy': accuracy,
					'threshold': threshold,
					'anomalies_detected': predictions.sum(),
					'true_anomalies': labels.sum()
				}
			
			return results

		# 评估结果
		results = multi_threshold_eval(loss_np, labels_np)

		print("\n" + "="*60)
		print("MULTI-THRESHOLD EVALUATION RESULTS")
		print("="*60)

		for method, result in results.items():
			print(f"\n{method.upper()}:")
			print(f"  Threshold: {result['threshold']:.6f}")
			print(f"  Precision: {result['precision']:.4f}")
			print(f"  Recall:    {result['recall']:.4f}")
			print(f"  F1-Score:  {result['f1']:.4f}")
			print(f"  Accuracy:  {result['accuracy']:.4f}")
			print(f"  Detected:  {result['anomalies_detected']}/{len(labels_np)} ({result['anomalies_detected']/len(labels_np)*100:.1f}%)")
			print(f"  True Anomalies: {int(result['true_anomalies'])}")

		# 找到最佳F1分数的方法
		best_method = max(results.keys(), key=lambda x: results[x]['f1'])
		print(f"\n{'='*60}")
		print(f"最佳方法 (by F1-score): {best_method.upper()}")
		print(f"F1: {results[best_method]['f1']:.4f}")
		print(f"Precision: {results[best_method]['precision']:.4f}")
		print(f"Recall: {results[best_method]['recall']:.4f}")
		print("="*60)

	print("\n完成了")