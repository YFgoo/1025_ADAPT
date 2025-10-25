from models.Autoformer import Model
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import torch.nn as nn
import torch
import datetime
import matplotlib.pyplot as plt
from util import SMAPE
from util import RMSE
from util import MSE
from util import MAPE
from util import MAE
import numpy as np
import os

os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
device = torch.device("cpu")
needTrain=True
loadMod=False
needPlot=False

class myDataset(Dataset):
    def __init__(self,data,tLen,pLen,labels,type="train"):
        super(myDataset, self).__init__()
        self.type=type
        if type!="test":
            self.x,self.decx,self.y,self.x_mark,self.decx_mark=self.split(data,tLen,pLen)
        elif type=="test":
            self.x, self.decx, self.y,self.labels,self.x_mark,self.decx_mark=self.splitTest(data,labels,tLen,pLen)

    def split(self,data,tLen,pLen):
        x=[]
        decx=[]
        y=[]
        x_mark=[]
        decx_mark=[]
        
        for i in range(0,len(data)-tLen-pLen,pLen):
            x.append(data[i:i+tLen])
            decx.append(data[i:i+tLen])
            y.append(data[i+tLen:i+tLen+pLen])
            
            # 创建虚拟时间标记 (可以是简单的时间序列索引)
            # 通常包含 [hour, day, month, weekday] 等时间特征，这里简化为4个特征
            x_time_mark = self.create_time_marks(i, tLen)
            dec_time_mark = self.create_time_marks(i, tLen)  # decoder 输入的时间标记
            
            x_mark.append(x_time_mark)
            decx_mark.append(dec_time_mark)
        
        x=torch.tensor(x,dtype=torch.float)
        y=torch.tensor(y,dtype=torch.float)
        decx=torch.tensor(decx,dtype=torch.float)
        x_mark=torch.tensor(x_mark,dtype=torch.float)
        decx_mark=torch.tensor(decx_mark,dtype=torch.float)
        return x,decx,y,x_mark,decx_mark

    def splitTest(self,data,labels,tLen,pLen):
        x=[]
        decx=[]
        y=[]
        nlabels=[]
        x_mark=[]
        decx_mark=[]
        
        for i in range(0,len(data)-tLen-pLen,pLen):
            x.append(data[i:i+tLen])
            decx.append(data[i:i+tLen])
            y.append(data[i+tLen:i+tLen+pLen])
            nlabels.append(labels[i+tLen:i+tLen+pLen])
            
            # 创建虚拟时间标记
            x_time_mark = self.create_time_marks(i, tLen)
            dec_time_mark = self.create_time_marks(i, tLen)
            
            x_mark.append(x_time_mark)
            decx_mark.append(dec_time_mark)
        
        x=torch.tensor(x,dtype=torch.float)
        y=torch.tensor(y,dtype=torch.float)
        decx=torch.tensor(decx,dtype=torch.float)
        nlabels=torch.tensor(nlabels,dtype=torch.float)
        x_mark=torch.tensor(x_mark,dtype=torch.float)
        decx_mark=torch.tensor(decx_mark,dtype=torch.float)
        return x,decx,y,nlabels,x_mark,decx_mark

    def create_time_marks(self, start_idx, length):
        """创建虚拟时间标记，通常包含时间特征如小时、天等"""
        # 这里创建4个时间特征：简单的循环模式来模拟时间特征
        time_marks = []
        for j in range(length):
            hour = ((start_idx + j) % 24) / 24.0  # 小时特征 (0-1)
            day = ((start_idx + j) // 24 % 7) / 7.0  # 星期特征 (0-1)
            month = ((start_idx + j) // (24*30) % 12) / 12.0  # 月份特征 (0-1)
            weekday = ((start_idx + j) // 24 % 7) / 7.0  # 工作日特征 (0-1)
            time_marks.append([hour, day, month, weekday])
        return time_marks

    def __getitem__(self, item):
        item=item%self.__len__()
        if self.type!="test":
            return (self.x[item],self.decx[item],self.y[item],self.x_mark[item],self.decx_mark[item])
        else:
            return (self.x[item], self.decx[item], self.y[item],self.labels[item],self.x_mark[item],self.decx_mark[item])

    def __len__(self):
        return len(self.x)

def train(dataloader,model,loss_fn,optimizer):
    size = len(dataloader.dataset)
    model.train()
    for i,batch in enumerate(dataloader):
        if len(batch) == 5:  # train/validate: (x,decx,y,x_mark,decx_mark)
            x,decx,y,x_mark,decx_mark = batch
        else:  # 兼容旧格式
            x,decx,y = batch[:3]
            # 创建虚拟时间标记
            batch_size, seq_len, _ = x.shape
            x_mark = torch.zeros(batch_size, seq_len, 4)
            decx_mark = torch.zeros(batch_size, seq_len, 4)
            
        x,decx,y = x.to(device),decx.to(device),y.to(device)
        x_mark,decx_mark = x_mark.to(device),decx_mark.to(device)
        
        # 调用模型时传入时间标记
        pred=model(x,decx,x_mark,decx_mark)
        loss=loss_fn(pred,y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if i%100==0:
            loss, current = loss.item(), i * len(x)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

def test(dataloader,model,loss_fn):
    loss=0
    count=0
    model.eval()
    for i,batch in enumerate(dataloader):
        if len(batch) == 6:  # test: (x,decx,y,labels,x_mark,decx_mark)
            x,decx,y,label,x_mark,decx_mark = batch
        else:  # 兼容旧格式
            x,decx,y,label = batch
            batch_size, seq_len, _ = x.shape
            x_mark = torch.zeros(batch_size, seq_len, 4)
            decx_mark = torch.zeros(batch_size, seq_len, 4)
            
        x, decx, y,label = x.to(device), decx.to(device), y.to(device),label.to(device)
        x_mark,decx_mark = x_mark.to(device),decx_mark.to(device)
        x_mark,decx_mark = x_mark.to(device),decx_mark.to(device)
        
        pred = model(x, decx, x_mark, decx_mark)
        loss += loss_fn(pred, y).item()
        count+=1
    return loss/count


def record(dataloader,model,loss_fn):
    loss=0
    model = model.to(device)
    model.eval()
    diffs=[]
    labels=[]
    for i,batch in enumerate(dataloader):
        x,decx,y,label,x_mark,decx_mark = batch
        x, decx, y,label = x.to(device), decx.to(device), y.to(device),label.to(device)
        x_mark,decx_mark = x_mark.to(device),decx_mark.to(device)
        pred = model(x, decx, x_mark, decx_mark)
        loss += loss_fn(pred, y).item()
        diff=torch.pow(y-pred,2)
        labels.append(label.cpu().detach())
        diff=diff.sum(dim=-1)
        diffs.append(diff.cpu().detach())
    diffs=torch.cat(diffs,dim=0)
    labels=torch.cat(labels,dim=0)
    diffs=diffs.numpy()
    labels=labels.numpy()
    np.save("predDiff.npy",diffs)
    np.save("correLabels.npy",labels)
    return diffs

def loadModel(path,tLen,pLen,ndim):
    model = Model(tLen,pLen,ndim,ndim,ndim,e_layers=2, d_layers=2)
    model.load_state_dict(torch.load(path))
    return model


def computeLSMErro(pred,act,mask,choice):#batch,seqlen,fealen
    SMAPEErro = SMAPE(pred[:, :, choice], act[:, :, choice])
    RMSEErro = RMSE(pred[:, :, choice], act[:, :, choice])
    MAEErro = MAE(pred[:, :, choice], act[:, :, choice])
    MAPEErro = MAPE(pred[:, :, choice], act[:, :, choice])
    MSEErro = MSE(pred[:, :, choice], act[:, :, choice])
    SMAPEErroMask = SMAPE(pred[:, :, choice], act[:, :, choice], mask[:, :, choice])
    RMSEErroMask = RMSE(pred[:, :, choice], act[:, :, choice], mask[:, :, choice])
    MAEErroMask = MAE(pred[:, :, choice], act[:, :, choice], mask[:, :, choice])
    MAPEErroMask = MAPE(pred[:, :, choice], act[:, :, choice], mask[:, :, choice])
    MSEErroMask = MSE(pred[:, :, choice], act[:, :, choice], mask[:, :, choice])
    return np.array([SMAPEErro, RMSEErro, MAEErro, MAPEErro, MSEErro]), \
           np.array([SMAPEErroMask, RMSEErroMask, MAEErroMask, MAPEErroMask, MSEErroMask])


def plot(dataloader,model,pLen):
    model.eval()
    preds = []
    acts = []
    cerros = np.zeros(5)
    coerros = np.zeros(5)
    merros= np.zeros(5)
    moerros=np.zeros(5)
    ccount = 0
    mcount=0
    occount=0
    omcount=0
    batch = 0
    silence = 1
    for i, batch_data in enumerate(dataloader):
        if len(batch_data) == 6:  # test format with time marks
            x, decx, y, mask, x_mark, decx_mark = batch_data
        else:  # old format without time marks
            x, decx, y, mask = batch_data
            batch_size, seq_len, _ = x.shape
            x_mark = torch.zeros(batch_size, seq_len, 4)
            decx_mark = torch.zeros(batch_size, seq_len, 4)
            
        batch = max(batch, x.shape[0])
        pred = model(x, decx, x_mark, decx_mark)#batch,seqLen,feaLen
        silence -= 1
        if x.shape[0] == batch and silence == 0:
            preds.append(pred)
            acts.append(y)
            silence = pLen+100
        ymask=y>-1
        _,erro=computeLSMErro(pred,y,ymask,0)
        _, oerr = computeLSMErro(pred, y, mask,0)
        cerros += erro*ymask[:,:,0].sum().item()
        coerros += oerr*mask[:,:,0].sum().item()
        _,erro=computeLSMErro(pred,y,ymask,1)
        _, oerr = computeLSMErro(pred, y, mask, 1)
        merros+=erro*ymask[:,:,1].sum().item()
        moerros+=oerr*mask[:,:,1].sum().item()
        ccount += ymask[:,:,0].sum().item()
        mcount+=ymask[:,:,1].sum().item()
        occount+=mask[:,:,0].sum().item()
        omcount+=mask[:,:,1].sum().item()
    preds = torch.cat(preds, 1)
    preds = preds.reshape([preds.shape[0] * preds.shape[1], preds.shape[2]])
    acts = torch.cat(acts, 1)
    acts = acts.reshape(preds.shape)
    if needPlot:
        plt.plot(acts[:500, 0].detach().numpy(), label="act")
        plt.plot(preds[:500, 0].detach().numpy(), label="pred")
        plt.legend()
        plt.show()
    cerros /= ccount
    coerros /= occount
    merros/=mcount
    moerros/=omcount
    print("total-----SMAPE:%f,RMSE:%f,MAE:%f,MAPE:%f,MSE:%f" % (cerros[0], cerros[1], cerros[2], cerros[3], cerros[4]))
    print("extreme---SMAPE:%f,RMSE:%f,MAE:%f,MAPE:%f,MSE:%f" % (coerros[0], coerros[1], coerros[2], coerros[3], coerros[4]))
    return cerros, coerros, merros,moerros





def trans(
    trainData, testData, validate, labels,
    tLen: int = 100,
    pLen: int = 5,
    batch_size: int = 100,
    epochs: int = 10,
    lr: float = 1e-4,
    num_workers: int = 0,
    ndim: int | None = None,
    e_layers: int = 2,
    d_layers: int = 2,
    shuffle: bool = True,
    modelPath: str = "AutFModelCPUFilter.pth",
    device_str: str | None = None,
    early_stop_patience: int = 3,
):

    global device
    if device_str is not None:
        if device_str.lower() == "cuda" and torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

    if ndim is None:
        ndim = trainData.shape[-1]

    dataset = myDataset(trainData, tLen, pLen, labels, "train")
    testset = myDataset(testData, tLen, pLen, labels, "test")
    validateSet = myDataset(validate, tLen, pLen, labels, "validate")

    train_dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=shuffle)
    test_dataloader  = DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    val_dataloader   = DataLoader(validateSet, batch_size=batch_size, num_workers=num_workers, shuffle=False)

    loss_fn = nn.MSELoss()
    if not loadMod:
        model = Model(tLen, pLen, ndim, ndim, ndim, e_layers=e_layers, d_layers=d_layers).to(device)
    else:
        model = loadModel(modelPath, tLen, pLen, ndim).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    bestLoss = 999999999

    if needTrain:
        last_loss = 9999999
        count = 0
        for t in range(epochs):
            print(f"Epoch {t + 1}\n-------------------------------")
            train(train_dataloader, model, loss_fn, optimizer)
            test_loss = test(test_dataloader, model, loss_fn)

            if last_loss < test_loss:
                count += 1
            else:
                count = 0
            if count >= early_stop_patience:
                break

            if test_loss < bestLoss:
                bestLoss = test_loss
                torch.save(model.cpu().state_dict(), modelPath)
                model = model.to(device)
            last_loss = test_loss
            print("test loss:%f", test_loss)

        print("Done!")
        print("Saved PyTorch Model State to " + modelPath)

    model = loadModel(modelPath, tLen, pLen, ndim)
    model = model.to('cpu')
    diffs = record(test_dataloader, model, loss_fn)
    return diffs
