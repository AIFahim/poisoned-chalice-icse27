"""Probe trained for the LOW-FPR TAIL instead of average separation.

S_final = 0.5*(AUC + S_novelty), and S_novelty is ~0.987*TPR@1%FPR (measured: 96.8% of members
are caught by no reference attack, mean w_i=0.9873). TPR@1%FPR depends ONLY on how members rank
against the top ~1% of non-members -- yet every probe we have trained used BCE, which optimises
average separation. Classic attacks reach TPR ~0.016 and we reach 0.4033, so the features are
strong; the objective is what has never been aligned with the metric.

Loss: BCE + a margin ranking term between every positive and the hardest alpha-fraction of
negatives in the batch. That term is a direct surrogate for partial AUC over [0, alpha] FPR.
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, glob, argparse
from sklearn.metrics import roc_auc_score
S="/scratch/25275311/"; H="/home/people/25275311/mia/"
dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
ap=argparse.ArgumentParser()
ap.add_argument("--alpha", type=float, default=0.02)   # hardest 2% of negatives
ap.add_argument("--lam", type=float, default=1.0)      # weight on the tail term
ap.add_argument("--margin", type=float, default=1.0)
ap.add_argument("--tag", default="tail")
a=ap.parse_args()

def tpr_at_fpr(y,s,fpr=0.01):
    neg=np.sort(s[y==0])[::-1]; thr=neg[max(0,int(len(neg)*fpr)-1)]
    return float((s[y==1]>thr).mean())

parts=sorted(glob.glob(S+"qw3act_train_*.npy"), key=lambda p:int(p.split("_")[-1].split(".")[0]))
Xtr=np.vstack([np.load(p) for p in parts]).astype(np.float32)
mtr=pd.concat([pd.read_csv(p.replace(".npy","_meta.csv")) for p in parts],ignore_index=True)
ytr=(mtr["membership"]=="member").astype(np.float32).values
Xv=np.load(S+"qw3act_val.npy").astype(np.float32)
mv=pd.read_csv(S+"qw3act_val_meta.csv"); lab=mv["membership"].notna().values
yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
mu=Xtr.mean(0); sd=Xtr.std(0)+1e-6; Xtr=(Xtr-mu)/sd; Xv=(Xv-mu)/sd
idx=np.random.RandomState(0).permutation(len(Xtr)); cut=int(0.9*len(Xtr)); tri,vai=idx[:cut],idx[cut:]
Xt=torch.tensor(Xtr[tri]).to(dev); yt=torch.tensor(ytr[tri]).to(dev)
Xe=torch.tensor(Xtr[vai]).to(dev); ye=ytr[vai]
Xvl=torch.tensor(Xv[lab]).to(dev); Xall=torch.tensor(Xv).to(dev); D=Xtr.shape[1]
print("Xtr",Xtr.shape,"alpha",a.alpha,"lam",a.lam,flush=True)
torch.manual_seed(0)
net=nn.Sequential(nn.Linear(D,1024),nn.ReLU(),nn.Dropout(0.4),nn.Linear(1024,1)).to(dev)
opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4); bce=nn.BCEWithLogitsLoss()

def tail_loss(sc, lb):
    pos=sc[lb>0.5]; neg=sc[lb<0.5]
    if pos.numel()==0 or neg.numel()==0: return sc.sum()*0.0
    k=max(1,int(a.alpha*neg.numel()))
    hard,_=torch.topk(neg,k)                      # the negatives that set the 1%-FPR threshold
    d=a.margin-(pos.unsqueeze(1)-hard.unsqueeze(0))
    return torch.clamp(d,min=0).mean()

# select on holdout TPR@1%, not AUC: selecting on AUC is what the metric is NOT.
best=-1; st=None; pat=0
for ep in range(200):
    net.train()
    for bi in range(0,len(Xt),4096):
        xb,yb=Xt[bi:bi+4096],yt[bi:bi+4096]
        opt.zero_grad()
        sc=net(xb).squeeze(1)
        (bce(sc,yb)+a.lam*tail_loss(sc,yb)).backward(); opt.step()
    net.eval()
    with torch.no_grad(): p=torch.sigmoid(net(Xe).squeeze(1)).cpu().numpy()
    et=tpr_at_fpr(ye,p)
    if et>best: best=et; st={k:v.clone() for k,v in net.state_dict().items()}; pat=0
    else: pat+=1
    if ep%10==0: print("ep",ep,"holdout TPR@1%% %.4f (best %.4f)"%(et,best),flush=True)
    if pat>=20: break
net.load_state_dict(st); net.eval()
with torch.no_grad():
    pl=torch.sigmoid(net(Xvl).squeeze(1)).cpu().numpy()
    pa=torch.sigmoid(net(Xall).squeeze(1)).cpu().numpy()
A=roc_auc_score(yv,pl); T=tpr_at_fpr(yv,pl)
print("\nTAIL probe (alpha=%.3f lam=%.2f): AUC=%.4f  TPR@1%%=%.4f  proxy=%.4f"%(a.alpha,a.lam,A,T,0.5*(A+T)),flush=True)
print("qw3 BCE baseline:                 AUC=0.9302  TPR@1%=0.4033  proxy=0.6667",flush=True)
mv[["sample_id"]].assign(membership_score=pa).to_csv(H+"sub_%s.csv"%a.tag,index=False)
print("TAILPROBE_DONE wrote sub_%s.csv"%a.tag,flush=True)
