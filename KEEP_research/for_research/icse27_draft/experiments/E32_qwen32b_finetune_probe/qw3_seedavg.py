"""Seed-averaged probe on the full 49k qw3 activations.

Every probe to date is a single seed, and TPR@1%FPR was measured to carry ~0.05 seed variance
-- worth ~0.025 on S_final, which is larger than the entire spread of our top-6 LB submissions.
Averaging predictions over seeds should cut that variance regardless of how the context test
lands. Trains on train.csv only; the 2500 labeled val rows are never used for fitting.
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, glob
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
S="/scratch/25275311/"; H="/home/people/25275311/mia/"
dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
NSEED=10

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
Xvl=torch.tensor(Xv[lab]).to(dev); Xall=torch.tensor(Xv).to(dev); D=Xtr.shape[1]
print("Xtr",Xtr.shape,"D",D,flush=True)

accl=[]; acca=[]
for sd_i in range(NSEED):
    idx=np.random.RandomState(100+sd_i).permutation(len(Xtr)); cut=int(0.9*len(Xtr))
    tri,vai=idx[:cut],idx[cut:]
    Xt=torch.tensor(Xtr[tri]).to(dev); yt=torch.tensor(ytr[tri]).to(dev)
    Xe=torch.tensor(Xtr[vai]).to(dev); ye=ytr[vai]
    torch.manual_seed(sd_i)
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
    with torch.no_grad():
        pl=torch.sigmoid(net(Xvl).squeeze(1)).cpu().numpy()
        pa=torch.sigmoid(net(Xall).squeeze(1)).cpu().numpy()
    accl.append(pl); acca.append(pa)
    print("seed %d  AUC=%.4f TPR@1%%=%.4f"%(sd_i,roc_auc_score(yv,pl),tpr_at_fpr(yv,pl)),flush=True)
    del Xt,yt,Xe; torch.cuda.empty_cache()

sa=[roc_auc_score(yv,p) for p in accl]; st_=[tpr_at_fpr(yv,p) for p in accl]
print("\nsingle-seed  AUC %.4f +- %.4f   TPR %.4f +- %.4f"%(np.mean(sa),np.std(sa),np.mean(st_),np.std(st_)),flush=True)
# rank-average is the right pooling: probe outputs are not calibrated across seeds
ml=np.mean([rankdata(p) for p in accl],0); ma=np.mean([rankdata(p) for p in acca],0)
A=roc_auc_score(yv,ml); T=tpr_at_fpr(yv,ml)
print("SEEDAVG(%d)  AUC=%.4f  TPR@1%%=%.4f  proxy=%.4f"%(NSEED,A,T,0.5*(A+T)),flush=True)
print("baseline qw3 single seed: AUC .9302 TPR .4033 proxy .6667",flush=True)
mv[["sample_id"]].assign(membership_score=ma).to_csv(H+"sub_qw3_seedavg.csv",index=False)
print("SEEDAVG_DONE wrote sub_qw3_seedavg.csv",flush=True)
