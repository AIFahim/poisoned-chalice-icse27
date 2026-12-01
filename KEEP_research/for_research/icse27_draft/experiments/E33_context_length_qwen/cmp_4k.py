"""Does 4096 beat 2048? Paired 5-seed comparison at matched rows.

2048 beat 512 by AUC +0.0074 (se .0007) and proxy +0.029, so the obvious question is whether the
trend continues. Both arms train on the SAME first 8000 rows with the same seeds/schedule, so
context length is the only difference. 5 seeds because the single-seed 512-vs-2048 run gave the
WRONG SIGN on TPR (-0.0253 vs the true +0.0506).
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, os
from sklearn.metrics import roc_auc_score
S="/scratch/25275311/"
dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
N=8000; NS=5

def tpr_at_fpr(y,s,fpr=0.01):
    neg=np.sort(s[y==0])[::-1]; thr=neg[max(0,int(len(neg)*fpr)-1)]
    return float((s[y==1]>thr).mean())

def arm(tag, Xtr_raw, ytr, Xv_raw, lab, yv, seed):
    Xtr=Xtr_raw.astype(np.float32); Xv=Xv_raw.astype(np.float32)
    mu=Xtr.mean(0); sd=Xtr.std(0)+1e-6; Xtr=(Xtr-mu)/sd; Xv=(Xv-mu)/sd
    idx=np.random.RandomState(seed).permutation(len(Xtr)); cut=int(0.9*len(Xtr))
    tri,vai=idx[:cut],idx[cut:]
    Xt=torch.tensor(Xtr[tri]).to(dev); yt=torch.tensor(ytr[tri]).to(dev)
    Xe=torch.tensor(Xtr[vai]).to(dev); ye=ytr[vai]
    Xvl=torch.tensor(Xv[lab]).to(dev); D=Xtr.shape[1]
    torch.manual_seed(seed)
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
    a=roc_auc_score(yv,p); t=tpr_at_fpr(yv,p)
    print("%-12s D=%-6d holdout=%.4f  AUC=%.4f  TPR@1%%=%.4f  proxy=%.4f"%(tag,D,best,a,t,0.5*(a+t)),flush=True)
    del Xt,yt,Xe,Xvl; torch.cuda.empty_cache()
    return a,t

mv=pd.read_csv(S+"qwctx_val_meta.csv"); lab=mv["membership"].notna().values
yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
mtr=pd.read_csv(S+"qwctx_train0_meta.csv").iloc[:N]
ytr=(mtr["membership"]=="member").astype(np.float32).values
X2k=np.load(S+"qwctx_train0.npy")[:N]; V2k=np.load(S+"qwctx_val.npy")
X4k=np.load(S+"qw4k_train0.npy")[:N];  V4k=np.load(S+"qw4k_val.npy")
print("rows",N,"labeled val",int(lab.sum()),"D2k",X2k.shape[1],"D4k",X4k.shape[1],flush=True)
A={"2048":[],"4096":[]}; T={"2048":[],"4096":[]}
for s in range(NS):
    a,t=arm("2048 s%d"%s, X2k, ytr, V2k, lab, yv, s); A["2048"].append(a); T["2048"].append(t)
    a,t=arm("4096 s%d"%s, X4k, ytr, V4k, lab, yv, s); A["4096"].append(a); T["4096"].append(t)
for k in ("2048","4096"):
    print("%-5s  AUC %.4f +- %.4f   TPR %.4f +- %.4f"%(k,np.mean(A[k]),np.std(A[k]),np.mean(T[k]),np.std(T[k])),flush=True)
pA=np.array(A["4096"])-np.array(A["2048"]); pT=np.array(T["4096"])-np.array(T["2048"])
seA=np.std(pA,ddof=1)/np.sqrt(NS); seT=np.std(pT,ddof=1)/np.sqrt(NS)
print("\nPAIRED DELTA 4096-2048 over %d seeds:"%NS,flush=True)
print("  AUC  %+.4f  (se %.4f)  %s"%(pA.mean(),seA,"REAL" if abs(pA.mean())>2*seA else "noise"),flush=True)
print("  TPR  %+.4f  (se %.4f)  %s"%(pT.mean(),seT,"REAL" if abs(pT.mean())>2*seT else "noise"),flush=True)
print("  proxy %+.4f"%(0.5*(pA.mean()+pT.mean())),flush=True)
print("CMP4K_DONE",flush=True)
