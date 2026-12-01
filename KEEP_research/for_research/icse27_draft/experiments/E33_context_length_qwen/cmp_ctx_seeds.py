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

def arm(tag, Xtr_raw, ytr, Xv_raw, lab, yv, seed=0):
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
    auc=roc_auc_score(yv,p); tpr=tpr_at_fpr(yv,p)
    print("%-10s D=%-6d holdout=%.4f  val AUC=%.4f  TPR@1%%=%.4f  proxy=%.4f"
          %(tag,D,best,auc,tpr,0.5*(auc+tpr)),flush=True)
    return auc,tpr

mv=pd.read_csv(S+"qw3act_val_meta.csv"); lab=mv["membership"].notna().values
yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
mtr=pd.read_csv(S+"qw3act_train_0_meta.csv").iloc[:N]
ytr=(mtr["membership"]=="member").astype(np.float32).values
print("rows",N,"labeled val",lab.sum(),flush=True)

NS=5
X512=np.load(S+"qw3act_train_0.npy")[:N]; V512=np.load(S+"qw3act_val.npy")
X2k =np.load(S+"qwctx_train0.npy")[:N];   V2k =np.load(S+"qwctx_val.npy")
A5={"512":[],"2048":[]}; T5={"512":[],"2048":[]}
for s in range(NS):
    a,t=arm("512ctx s%d"%s,  X512, ytr, V512, lab, yv, seed=s); A5["512"].append(a); T5["512"].append(t)
    a,t=arm("2048ctx s%d"%s, X2k,  ytr, V2k,  lab, yv, seed=s); A5["2048"].append(a); T5["2048"].append(t)
import statistics as st
for k in ("512","2048"):
    print("%-5s  AUC %.4f +- %.4f   TPR %.4f +- %.4f"%(k,np.mean(A5[k]),np.std(A5[k]),np.mean(T5[k]),np.std(T5[k])),flush=True)
dA=np.mean(A5["2048"])-np.mean(A5["512"]); dT=np.mean(T5["2048"])-np.mean(T5["512"])
# paired over seeds: same split per seed in both arms, so the pairing removes split variance
pA=np.array(A5["2048"])-np.array(A5["512"]); pT=np.array(T5["2048"])-np.array(T5["512"])
seA=np.std(pA,ddof=1)/np.sqrt(NS); seT=np.std(pT,ddof=1)/np.sqrt(NS)
print("\nPAIRED DELTA over %d seeds:"%NS,flush=True)
print("  AUC  %+.4f  (se %.4f)  %s"%(dA,seA,"REAL" if abs(dA)>2*seA else "noise"),flush=True)
print("  TPR  %+.4f  (se %.4f)  %s"%(dT,seT,"REAL" if abs(dT)>2*seT else "noise"),flush=True)
print("  proxy %+.4f"%(0.5*(dA+dT)),flush=True)
print("CMPSEED_DONE",flush=True)
