"""A probe trained on the NOVELTY objective instead of plain membership.

The metric is S = 1/2(AUC + S_novelty), where
    S_novelty = (1/|T|) * sum_{i in M} (1 - k_i/N)
so a member that every reference attack already catches contributes ~0, and one they all miss
contributes 1. Every probe we have trained treats those two members identically -- it optimises
AUC and hopes novelty follows.

This trains the SAME architecture with per-sample weights w_i = 1 - k_i/N on members (non-members
keep weight 1, they still define the 1% FPR threshold). The probe therefore spends its capacity on
exactly the members the metric pays for, and should be decorrelated from our AUC driver by
construction -- which is the bar that re-pooled features (r=0.85) and Mellum (r=0.81) both failed.

Uses FROZEN 15b features (not ft2/fusion) so it differs from the driver in features AND objective.
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, glob
from sklearn.metrics import roc_auc_score
S="/scratch/25275311/"; H="/home/people/25275311/mia/"
dev=torch.device("cuda")
REFS=["neg_loss","mink20","mink20pp"]

ref=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(S+"ref_train_*.csv"))],ignore_index=True)
meta=pd.read_csv(S+"act_trainfull_15b_meta.csv")
assert len(ref)==len(meta)==49040,(len(ref),len(meta))
assert (ref["sample_id"].values==meta["sample_id"].values).all(),"ref/feature row mismatch"
y=(meta["membership"]=="member").astype(np.float32).values

# k_i: how many reference attacks catch member i at 1% FPR (threshold set on non-members)
k=np.zeros(len(ref))
for c in REFS:
    s=ref[c].values.astype(np.float64)
    s=np.nan_to_num(s,nan=np.nanmin(s[~np.isnan(s)]))
    thr=np.quantile(s[y==0],0.99)
    k+=((s>thr)&(y==1)).astype(int)
w=1.0-k/len(REFS)
print("members=%d  caught-by-all=%d  caught-by-none=%d  mean w on members=%.3f"%(
    int(y.sum()), int((k==len(REFS))[y==1].sum()), int((k==0)[y==1].sum()), w[y==1].mean()),flush=True)
sw=np.where(y==1, w, 1.0).astype(np.float32)   # non-members keep weight 1 (they set the threshold)

X=np.load(S+"act_trainfull_15b.npy").astype(np.float32)
Xv=np.load(S+"act_15b.npy").astype(np.float32)
mv=pd.read_csv(S+"act_15b_meta.csv"); lab=mv["membership"].notna().values
yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
mu=X.mean(0); sd=X.std(0)+1e-6; X=(X-mu)/sd; Xv=(Xv-mu)/sd
idx=np.random.RandomState(0).permutation(len(X)); cut=int(0.9*len(X))
tri,vai=idx[:cut],np.sort(idx[cut:])
Xt=torch.tensor(X[tri]).to(dev); yt=torch.tensor(y[tri]).to(dev); wt=torch.tensor(sw[tri]).to(dev)
Xe=torch.tensor(X[vai]).to(dev); ye=y[vai]; we=sw[vai]
Xvl=torch.tensor(Xv[lab]).to(dev); Xall=torch.tensor(Xv).to(dev); D=X.shape[1]
torch.manual_seed(0)
net=nn.Sequential(nn.Linear(D,1024),nn.ReLU(),nn.Dropout(0.4),nn.Linear(1024,1)).to(dev)
opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4)
lf=nn.BCEWithLogitsLoss(reduction="none")

def weighted_novelty_auc(scores,yy,ww):
    """Proxy for the metric's novelty term on a holdout: weighted recall of members above the
    1% FPR threshold."""
    thr=np.quantile(scores[yy==0],0.99)
    c=(scores>thr)&(yy==1)
    return ww[c].sum()/ww[yy==1].sum()

best=-1;st=None;pat=0
for ep in range(200):
    net.train()
    for bi in range(0,len(Xt),4096):
        opt.zero_grad()
        l=(lf(net(Xt[bi:bi+4096]).squeeze(1),yt[bi:bi+4096])*wt[bi:bi+4096]).mean()
        l.backward(); opt.step()
    net.eval()
    with torch.no_grad(): p=torch.sigmoid(net(Xe).squeeze(1)).cpu().numpy()
    nov=weighted_novelty_auc(p,ye,we)          # select on NOVELTY, not AUC
    if nov>best: best=nov;st={kk:v.clone() for kk,v in net.state_dict().items()};pat=0
    else: pat+=1
    if ep%10==0: print("  ep %d holdout novelty %.4f (best %.4f) auc %.4f"%(ep,nov,best,roc_auc_score(ye,p)),flush=True)
    if pat>=15: break
net.load_state_dict(st); net.eval()
with torch.no_grad():
    va=roc_auc_score(yv,torch.sigmoid(net(Xvl).squeeze(1)).cpu().numpy())
    p=torch.sigmoid(net(Xall).squeeze(1)).cpu().numpy()
print("NOVELTY-PROBE val AUC=%.4f (expected LOWER than 0.870 -- it optimises novelty, not AUC)"%va,flush=True)
torch.save({"state":st,"mu":mu,"sd":sd,"D":D,"val_auc":va},S+"probe_novelty_trained.pt")
mv[["sample_id"]].assign(membership_score=p).to_csv(H+"sub_novtrained.csv",index=False)
print("NOVPROBE_DONE",flush=True)
