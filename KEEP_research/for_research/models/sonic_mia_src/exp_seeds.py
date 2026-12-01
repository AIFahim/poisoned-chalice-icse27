"""B: 5-seed ensemble of the ft2 probe.

Every probe we have is a single seed. Averaging seeds is the most reliable variance reduction
available, and it should help the NOVELTY half disproportionately: TPR@1%FPR is decided by the
top ~25 predictions, where single-model noise bites hardest. The TPR experiment failed precisely
because that statistic is high-variance -- this attacks the variance instead of the objective.
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, glob
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import rankdata
S="/scratch/25275311/"; H="/home/people/25275311/mia/"
dev=torch.device("cuda")
parts=sorted(glob.glob(S+"ftact2_train_*.npy"), key=lambda p:int(p.split("_")[-1].split(".")[0]))
X=np.vstack([np.load(p) for p in parts]).astype(np.float32)
meta=pd.concat([pd.read_csv(p.replace(".npy","_meta.csv")) for p in parts],ignore_index=True)
y=(meta["membership"]=="member").astype(np.float32).values
Xv=np.load(S+"ftact2_val.npy").astype(np.float32); mv=pd.read_csv(S+"ftact2_val_meta.csv")
lab=mv["membership"].notna().values; yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
mu=X.mean(0); sd=X.std(0)+1e-6; X=(X-mu)/sd; Xv=(Xv-mu)/sd
def tpr_at(t,s,yy):
    f,tp,_=roc_curve(yy,s); ok=f<=t
    return float(tp[ok].max()) if ok.any() else 0.0
preds=[]; states=[]
for seed in range(5):
    torch.manual_seed(seed)
    idx=np.random.RandomState(seed).permutation(len(X)); cut=int(0.9*len(X))
    tri,vai=idx[:cut],np.sort(idx[cut:])
    Xt=torch.tensor(X[tri]).to(dev); yt=torch.tensor(y[tri]).to(dev)
    Xe=torch.tensor(X[vai]).to(dev); ye=y[vai]
    net=nn.Sequential(nn.Linear(X.shape[1],1024),nn.ReLU(),nn.Dropout(0.4),nn.Linear(1024,1)).to(dev)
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
    net.load_state_dict(st); net.eval(); states.append(st)
    with torch.no_grad(): p=torch.sigmoid(net(torch.tensor(Xv).to(dev)).squeeze(1)).cpu().numpy()
    preds.append(p)
    print("  seed %d: AUC=%.4f TPR@1%%=%.4f"%(seed,roc_auc_score(yv,p[lab]),tpr_at(0.01,p[lab],yv)),flush=True)
ens=np.mean([rankdata(p) for p in preds],axis=0)
auc=roc_auc_score(yv,ens[lab]); t1=tpr_at(0.01,ens[lab],yv)
solo=[(roc_auc_score(yv,p[lab]),tpr_at(0.01,p[lab],yv)) for p in preds]
print("RESULT_B single-seed mean: AUC=%.4f TPR@1%%=%.4f | 5-seed ENSEMBLE: AUC=%.4f TPR@1%%=%.4f  (ft2 baseline .8943/.3396)"
      %(np.mean([s[0] for s in solo]),np.mean([s[1] for s in solo]),auc,t1),flush=True)
torch.save({"states":states,"mu":mu,"sd":sd,"D":X.shape[1],"auc":auc,"tpr1":t1},S+"probe_seeds5.pt")
mv[["sample_id"]].assign(membership_score=ens).to_csv(H+"sub_seeds5.csv",index=False)
print("EXP_B_DONE",flush=True)
