"""Exact checkpoint selection function used by the study.
The historical mode name online10 also accepts an explicit patience argument.
"""
import numpy as np

# Source: mare/cross_task_evaluate.py :: select_epoch
def select_epoch(curve,column,maximize,mode,patience=10,delta=1e-6):
    values=curve[column].to_numpy(float);epochs=curve.epoch.to_numpy(int)
    if mode=='offline100':
        pos=int(np.argmax(values) if maximize else np.argmin(values))
        return int(epochs[pos]),int(epochs[-1]),False
    if mode!='online10':raise ValueError(mode)
    best=-np.inf if maximize else np.inf;chosen=0;stale=0
    for epoch,value in zip(epochs,values):
        improved=value>best+delta if maximize else value<best-delta
        if improved:best=value;chosen=int(epoch);stale=0
        else:stale+=1
        if stale>=patience:return chosen,int(epoch),True
    return chosen,int(epochs[-1]),False
