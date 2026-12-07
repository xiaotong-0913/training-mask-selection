"""Selected original full-budget MLP training implementation and its helpers.
Library API only; no historical directory or full-project import is required.
The function run_trajectory requires caller-supplied data, splits and configuration.
Its unused parent argument is retained to keep the original source unchanged.
"""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.optimize import brentq
from scipy.special import softmax
from sklearn.metrics import f1_score, balanced_accuracy_score, log_loss
from preprocessing import mcar_mask
POLICIES=['ES-Clean','ES-Mixed','ES-Joint']

# Source: mare/alignment.py :: objectives
def objectives(nll):
    nll=np.asarray(nll,dtype=float)
    return {'ES-Clean':float(nll[0]),'ES-Mixed':float(nll.mean()),'ES-Joint':float(.5*nll[0]+.5*nll[1:].mean())}

# Source: mare/alignment.py :: StopTracker
class StopTracker:
    def __init__(self,patience=10,delta=1e-6):
        self.patience=patience;self.delta=delta;self.best=float('inf');self.best_epoch=0;self.stale=0;self.stop_epoch=None
    def update(self,epoch,value):
        if self.stop_epoch is not None:return False
        improved=value<self.best-self.delta
        if improved:self.best=value;self.best_epoch=epoch;self.stale=0
        else:self.stale+=1
        if self.stale>=self.patience:self.stop_epoch=epoch
        return improved
    def result(self,budget):
        return {'best_epoch':self.best_epoch,'stop_epoch':self.stop_epoch or budget,'patience_triggered':self.stop_epoch is not None,'best_stop_nll':self.best}

# Source: mare/alignment.py :: make_model
def make_model(pre,classes,cfg):
    h1,h2=cfg['hidden']
    return nn.Sequential(nn.Linear(pre.width+len(pre.columns),h1),nn.ReLU(),nn.Dropout(cfg['dropout']),nn.Linear(h1,h2),nn.ReLU(),nn.Dropout(cfg['dropout']),nn.Linear(h2,classes))
# Source: mare/augmentation.py :: strategy_probabilities
def strategy_probabilities(name, rates, d):
    rates = np.asarray(rates)
    if len(rates) != 5 or rates[0] != 0:
        raise ValueError("This diagnostic requires one clean plus four nonzero rates")
    if name in ["uniform", "retain50", "retain80", "no_mask"]:
        q = {"uniform": .2, "retain50": .5, "retain80": .8, "no_mask": 1.}[name]
        return np.array([q] + [(1-q)/4]*4)
    if name == "fixed20":
        return (np.isclose(rates,.2)).astype(float)
    if name == "mean_matched":
        counts = np.floor(rates[1:]*d+.5)
        target = .5*counts.mean()/.8
        if not counts.min() < target < counts.max():
            raise ValueError("Cannot match severity while keeping 20% clean on this schema")
        beta = brentq(lambda b: float(softmax(-b*counts) @ counts)-target, -100, 100)
        return np.r_[.2, .8*softmax(-beta*counts)]
    raise ValueError(name)
# Source: mare/models.py :: predict
def predict(model, z):
    model.eval()
    with torch.no_grad():
        p = np.concatenate([model(torch.from_numpy(chunk)).softmax(1).numpy() for chunk in np.array_split(z, max(1, len(z) // 4096 + 1))]).astype(np.float64)
        return p / p.sum(axis=1, keepdims=True)
# Source: mare/run.py :: metrics
def metrics(y, p):
    p = np.asarray(p, dtype=np.float64)
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p.sum(1) <= 0):
        raise ValueError("invalid class probabilities")
    p = p / p.sum(axis=1, keepdims=True)
    labels = np.arange(p.shape[1])
    return {"macro_f1": float(f1_score(y, p.argmax(1), labels=labels, average="macro", zero_division=0)), "balanced_accuracy": float(balanced_accuracy_score(y, p.argmax(1))), "nll": float(log_loss(y, p, labels=labels))}
# Source: mare/revision_r1.py :: run_trajectory
def run_trajectory(name,seed,x,y,pre,split,parent,target,cfg):
    folder=target/name;folder.mkdir()
    checkpoints=folder/'epochs';checkpoints.mkdir()
    probs=strategy_probabilities('mean_matched',cfg['train_rates'],x.shape[1]) if name=='mean_matched' else np.array([float(name[1:])]+[(1-float(name[1:]))/4]*4)
    train=pre.encode(x.iloc[split['fit']]);valid=pre.encode(x.iloc[split['stop']]);yt=y[split['fit']];yv=y[split['stop']]
    torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    model=make_model(pre,len(np.unique(y)),cfg)
    opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate']);loss_fn=nn.CrossEntropyLoss()
    order_rng=np.random.default_rng(seed+1000);mask_rng=np.random.default_rng(seed+2000);vrng=np.random.default_rng(seed+3000)
    vmasks=[mcar_mask(valid[1],r,vrng) for r in cfg['train_rates']]
    vz=np.concatenate([pre.apply(valid[0],m) for m in vmasks]);vy=np.tile(yv,5)
    np.savez_compressed(folder/'validation_inputs.npz',row_id=split['stop'],y=yv,masks=np.stack(vmasks),rates=cfg['train_rates'])
    trackers={p:StopTracker(cfg['patience']) for p in POLICIES};full={p:StopTracker(cfg['epochs']+1) for p in POLICIES}
    rows=[];start=time.perf_counter()
    for epoch in range(1,cfg['epochs']+1):
        epoch_start=time.perf_counter()
        rates=mask_rng.choice(cfg['train_rates'],len(yt),p=probs);mask=mcar_mask(train[1],rates,mask_rng);z=pre.apply(train[0],mask);order=order_rng.permutation(len(yt));model.train();loss_sum=0.
        for batch in range(0,len(yt),cfg['batch_size']):
            idx=order[batch:batch+cfg['batch_size']];opt.zero_grad();loss=loss_fn(model(torch.from_numpy(z[idx])),torch.from_numpy(yt[idx]).long());loss.backward();opt.step();loss_sum+=loss.item()*len(idx)
        train_seconds=time.perf_counter()-epoch_start;validation_start=time.perf_counter()
        pred=predict(model,vz)
        nlls=[];f1s=[];row={'epoch':epoch,'train_nll':loss_sum/len(yt),'train_actual_missing':float(mask.mean()),'train_clean_fraction':float((~mask.any(1)).mean())}
        for i,r in enumerate(cfg['train_rates']):
            pp=pred[i*len(yv):(i+1)*len(yv)]
            nll=float(-np.log(np.clip(pp[np.arange(len(yv)),yv],1e-12,1)).mean());f1=metrics(yv,pp)['macro_f1']
            nlls.append(nll);f1s.append(f1);row[f'val_nll_{r:.2f}']=nll;row[f'val_f1_{r:.2f}']=f1
        obj=objectives(nlls)
        # Match historical floating-point reduction order for exact ES-Mixed replay.
        obj['ES-Mixed']=float(-np.log(np.clip(pred[np.arange(len(vy)),vy],1e-12,1)).mean())
        for policy,value in obj.items():trackers[policy].update(epoch,value);full[policy].update(epoch,value);row[policy+'_nll']=value
        row['val_clean_f1']=f1s[0];row['val_missing_f1']=float(np.mean(f1s[1:]));row['val_joint_f1']=.5*(row['val_clean_f1']+row['val_missing_f1'])
        row['train_seconds']=train_seconds;row['validation_seconds']=time.perf_counter()-validation_start
        io_start=time.perf_counter();torch.save(model.state_dict(),checkpoints/f'{epoch:03}.pt');row['checkpoint_seconds']=time.perf_counter()-io_start
        row['epoch_seconds']=time.perf_counter()-epoch_start;rows.append(row)
    pd.DataFrame(rows).to_csv(folder/'curves.csv',index=False)
    choices={p:t.result(cfg['epochs']) for p,t in trackers.items()}
    choices.update({p+'-FullBudget':t.result(cfg['epochs']) for p,t in full.items()})
    choices['Fixed100']={'best_epoch':cfg['epochs'],'stop_epoch':cfg['epochs'],'patience_triggered':False}
    (folder/'training.json').write_text(json.dumps({'seed':seed,'distribution':name,'probabilities':probs.tolist(),'epochs_run':cfg['epochs'],'seconds':time.perf_counter()-start},indent=2))
    print('TRAINED',target.parent.name,seed,name,flush=True)
