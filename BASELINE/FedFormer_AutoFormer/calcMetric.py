from omni_anomaly.eval_methods import pot_eval,searchThreshold
import numpy as np
import matplotlib.pyplot as plt
def divideData(datas,r1,r2):
    dim=datas.shape[-1]
    datas=datas.reshape([-1,dim])
    l=datas.shape[0]
    l1=int(l*r1)
    l2=int(l*r2)
    return datas[:l1],datas[l1:l1+l2],datas[l1+l2:]

def divideLabels(labels,r1,r2):
    labels=labels.reshape([-1])
    l=labels.shape[0]
    l1=int(l*r1)
    l2=int(l*r2)
    return labels[:l1],labels[l1:l1+l2],labels[l1+l2:]



scores=np.load("./predDiff.npy")
labels = np.load("./correLabels.npy")
print(scores.shape,labels.shape)
scores=scores.reshape([-1])
labels=labels.reshape([-1])
pot_result = searchThreshold(-scores[200:], labels[200:])
precision = pot_result['pot-precision']
recall = pot_result['pot-recall']
F1 = pot_result['pot-f1']
print(precision,recall,F1)
#plt.plot(scores)
plt.plot(labels)
plt.show()