"""Does context length carry MIA signal? 512 vs 2048 activations from the SAME adapter.

Fair comparison requires matching the training set: qw3 reported AUC .9302/TPR .4033 using all
49k train rows, but the 2048 extraction only covers 14k. Comparing those directly would blame
context for a row-count deficit. So both arms here train on the SAME first 14k rows with the
same seed, architecture and schedule -- context length is the only difference.
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, sys
from sklearn.metrics import roc_auc_score
S="/scratch/25275311/"
dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
N=14000

def tpr_at_fpr(y,s,fpr=0.01):
    neg=np.sort(s[y==0])[::-1]
    thr=neg[max(0,int(len(neg)*fpr)-1)]
    return float((s[y==1]>thr).mean())

def arm(tag, Xtr_raw, ytr, Xv_raw, lab, yv):
    Xtr=Xtr_raw.astype(np.float32); Xv=Xv_raw.astype(np.float32)
    mu=Xtr.mean(0); sd=Xtr.std(0)+1e-6; Xtr=(Xtr-mu)/sd; Xv=(Xv-mu)/sd
    idx=np.random.RandomState(0).permutation(len(Xtr)); cut=int(0.9*len(Xtr))
    tri,vai=idx[:cut],idx[cut:]
    Xt=torch.tensor(Xtr[tri]).to(dev); yt=torch.tensor(ytr[tri]).to(dev)
    Xe=torch.tensor(Xtr[vai]).to(dev); ye=ytr[vai]
    Xvl=torch.tensor(Xv[lab]).to(dev); D=Xtr.shape[1]
    torch.manual_seed(0)
    net=nn.Sequential(nn.Linear(D,1024),nn.ReLU(),nn.Dropout(0.4),nn.Linear(1024,1)).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4); lf=nn.BCEWithLogitsLoss()
    best=-1;st=None;pat=0
    for ep in range(200):
        net.train()
        for bi in range(0,len(Xt),4096):
            opt.zero_grad(); l=lf(net(Xt[bi:bi+4096]).squeeze(1),yt[bi:bi+4096]); l.backward(); opt.step()
        net.eval()
        with torch.no_grad(): ea=roc_auc_score(ye,torch.sigmoid(net(Xe).squeeze(1)).cpu().numpy())
        if ea>best: best=ea;st={k:v.clone() for k,v in net.state_dict().items()};pat=0
        else: pat+=1
        if pat>=15: break
    net.load_state_dict(st); net.eval()
    with torch.no_grad(): p=torch.sigmoid(net(Xvl).squeeze(1)).cpu().numpy()
    auc=roc_auc_score(yv,p); tpr=tpr_at_fpr(yv,p)
    print("%-10s D=%-6d holdout=%.4f  val AUC=%.4f  TPR@1%%=%.4f  proxy=%.4f"
          %(tag,D,best,auc,tpr,0.5*(auc+tpr)),flush=True)
    return auc,tpr

mv=pd.read_csv(S+"qw3act_val_meta.csv"); lab=mv["membership"].notna().values
yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
mtr=pd.read_csv(S+"qw3act_train_0_meta.csv").iloc[:N]
ytr=(mtr["membership"]=="member").astype(np.float32).values
print("rows",N,"labeled val",lab.sum(),flush=True)

r={}
r["512"]=arm("512ctx", np.load(S+"qw3act_train_0.npy")[:N], ytr,
             np.load(S+"qw3act_val.npy"), lab, yv)
r["2048"]=arm("2048ctx", np.load(S+"qwctx_train0.npy")[:N], ytr,
              np.load(S+"qwctx_val.npy"), lab, yv)
a0,t0=r["512"]; a1,t1=r["2048"]
print("\nDELTA 2048-512:  AUC %+.4f   TPR@1%% %+.4f   proxy %+.4f"
      %(a1-a0,t1-t0,0.5*((a1+t1)-(a0+t0))),flush=True)
print("CMPCTX_DONE",flush=True)
