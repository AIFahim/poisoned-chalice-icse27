"""Probe trained to maximise TPR@1%FPR, not AUC.

Why: S_novelty collapses to ~TPR@1%FPR here (97% of members are caught by no reference attack,
so w_i ~ 1), making the score ~ 1/2(AUC + TPR@1%FPR). Every probe we have minimises BCE and
early-stops on AUC -- an average-case ranking objective -- while half the score is decided by the
top 1% of predictions.

Two changes, separable so we can tell which one matters:
  (a) early-stop on TPR@1%FPR instead of AUC          (always on)
  (b) a partial-AUC surrogate: pairwise hinge between positives and the HARDEST negatives
      (the top --topq of negatives in the batch), which are exactly the ones setting the
      1%-FPR threshold. Weight --lam; lam=0 isolates (a) as a control.
"""
import argparse, numpy as np, pandas as pd, torch, torch.nn as nn, glob
from sklearn.metrics import roc_auc_score, roc_curve
ap=argparse.ArgumentParser()
ap.add_argument("--lam", type=float, default=1.0)
ap.add_argument("--topq", type=float, default=0.05)
ap.add_argument("--margin", type=float, default=1.0)
ap.add_argument("--feats", default="ft2", choices=["ft2","frozen"])
ap.add_argument("--tag", required=True)
a=ap.parse_args()
S="/scratch/25275311/"; H="/home/people/25275311/mia/"
dev=torch.device("cuda")
if a.feats=="ft2":
    parts=sorted(glob.glob(S+"ftact2_train_*.npy"), key=lambda p:int(p.split("_")[-1].split(".")[0]))
    X=np.vstack([np.load(p) for p in parts]).astype(np.float32)
    meta=pd.concat([pd.read_csv(p.replace(".npy","_meta.csv")) for p in parts],ignore_index=True)
    Xv=np.load(S+"ftact2_val.npy").astype(np.float32); mv=pd.read_csv(S+"ftact2_val_meta.csv")
else:
    X=np.load(S+"act_trainfull_15b.npy").astype(np.float32)
    meta=pd.read_csv(S+"act_trainfull_15b_meta.csv")
    Xv=np.load(S+"act_15b.npy").astype(np.float32); mv=pd.read_csv(S+"act_15b_meta.csv")
y=(meta["membership"]=="member").astype(np.float32).values
lab=mv["membership"].notna().values
yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
mu=X.mean(0); sd=X.std(0)+1e-6; X=(X-mu)/sd; Xv=(Xv-mu)/sd
idx=np.random.RandomState(0).permutation(len(X)); cut=int(0.9*len(X))
tri,vai=idx[:cut],np.sort(idx[cut:])
Xt=torch.tensor(X[tri]).to(dev); yt=torch.tensor(y[tri]).to(dev)
Xe=torch.tensor(X[vai]).to(dev); ye=y[vai]
Xvl=torch.tensor(Xv[lab]).to(dev); Xall=torch.tensor(Xv).to(dev); D=X.shape[1]

def tpr_at(fpr_t, s, yy):
    fpr,tpr,_=roc_curve(yy,s); ok=fpr<=fpr_t
    return float(tpr[ok].max()) if ok.any() else 0.0

torch.manual_seed(0)
net=nn.Sequential(nn.Linear(D,1024),nn.ReLU(),nn.Dropout(0.4),nn.Linear(1024,1)).to(dev)
opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4)
bce=nn.BCEWithLogitsLoss()
best=-1;st=None;pat=0
for ep in range(200):
    net.train()
    perm=torch.randperm(len(Xt),device=dev)
    for bi in range(0,len(perm),4096):
        b=perm[bi:bi+4096]
        s=net(Xt[b]).squeeze(1); yb=yt[b]
        loss=bce(s,yb)
        if a.lam>0:
            pos=s[yb==1]; neg=s[yb==0]
            if len(pos)>0 and len(neg)>8:
                k=max(1,int(len(neg)*a.topq))
                hard=torch.topk(neg,k).values              # highest-scoring negatives
                # pairwise hinge: every positive should beat every hard negative by `margin`
                d=a.margin-(pos.unsqueeze(1)-hard.unsqueeze(0))
                loss=loss+a.lam*torch.clamp(d,min=0).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): p=torch.sigmoid(net(Xe).squeeze(1)).cpu().numpy()
    t=tpr_at(0.01,p,ye)                                     # select on TPR@1%FPR
    if t>best: best=t;st={k:v.clone() for k,v in net.state_dict().items()};pat=0
    else: pat+=1
    if ep%10==0: print("  ep %d holdout TPR@1%%=%.4f (best %.4f) auc=%.4f"%(ep,t,best,roc_auc_score(ye,p)),flush=True)
    if pat>=20: break
net.load_state_dict(st); net.eval()
with torch.no_grad():
    pl=torch.sigmoid(net(Xvl).squeeze(1)).cpu().numpy()
    pa=torch.sigmoid(net(Xall).squeeze(1)).cpu().numpy()
auc=roc_auc_score(yv,pl); t1=tpr_at(0.01,pl,yv); t5=tpr_at(0.05,pl,yv)
print("RESULT tag=%-12s feats=%-6s lam=%.2f  AUC=%.4f  TPR@1%%=%.4f  TPR@5%%=%.4f  proxy=%.4f"
      "   (beat: ft2 AUC .8943 TPR@1%% .3396)"%(a.tag,a.feats,a.lam,auc,t1,t5,0.5*(auc+t1)),flush=True)
torch.save({"state":st,"mu":mu,"sd":sd,"D":D,"auc":auc,"tpr1":t1},S+f"probe_tpr_{a.tag}.pt")
mv[["sample_id"]].assign(membership_score=pa).to_csv(H+f"sub_tpr_{a.tag}.csv",index=False)
print("TPRPROBE_DONE",a.tag,flush=True)
