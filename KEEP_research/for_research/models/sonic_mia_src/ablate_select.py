"""Ablate token-SELECTION poolings against plain mean, same backbone and data.

Hypothesis (Min-K% family, incl. "What Hard Tokens Reveal" arXiv 2601.20885): membership signal
concentrates in LOW-confidence tokens, because a memorised file is predicted well even where
prediction is hard. Min-K% is our strongest pre-probe attack (LB .363 vs .283 plain loss) but has
only been applied to loss. Here the same selection is applied to activations.

This is a clean internal control: every arm uses the SAME backbone (ft2 checkpoint-5000), the same
49k rows and the same 2048-token window. Only the pooling differs -- so any gap is attributable to
selection, not coverage or model quality. `mean` is the arm that previously LOST to 512-token
pooling (0.8598 vs 0.8698), which is the result this is trying to overturn.
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, itertools
from sklearn.metrics import roc_auc_score, roc_curve
S="/scratch/25275311/"; H="/home/people/25275311/mia/"
dev=torch.device("cuda")
POOLS=["mean","mink20","maxk20","surp","max"]
mtr=pd.concat([pd.read_csv(S+"sel_train_%d_meta.csv"%i) for i in (0,1)],ignore_index=True)
y=(mtr["membership"]=="member").astype(np.float32).values
mv=pd.read_csv(S+"sel_val_meta.csv")
lab=mv["membership"].notna().values; yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
def load(pool):
    X=np.vstack([np.load(S+"sel_train_%d_%s.npy"%(i,pool)) for i in (0,1)]).astype(np.float32)
    Xv=np.load(S+"sel_val_%s.npy"%pool).astype(np.float32)
    return X,Xv
def tpr_at(t,s,yy):
    f,tp,_=roc_curve(yy,s); ok=f<=t
    return float(tp[ok].max()) if ok.any() else 0.0
def run(Xl,Xvl,tag):
    X=np.concatenate(Xl,1) if len(Xl)>1 else Xl[0]
    Xv=np.concatenate(Xvl,1) if len(Xvl)>1 else Xvl[0]
    mu=X.mean(0); sd=X.std(0)+1e-6; X=(X-mu)/sd; Xv=(Xv-mu)/sd
    idx=np.random.RandomState(0).permutation(len(X)); cut=int(0.9*len(X))
    tri,vai=idx[:cut],np.sort(idx[cut:])
    Xt=torch.tensor(X[tri]).to(dev); yt=torch.tensor(y[tri]).to(dev)
    Xe=torch.tensor(X[vai]).to(dev); ye=y[vai]
    Xvv=torch.tensor(Xv[lab]).to(dev)
    torch.manual_seed(0)
    net=nn.Sequential(nn.Linear(X.shape[1],1024),nn.ReLU(),nn.Dropout(0.4),nn.Linear(1024,1)).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4); lf=nn.BCEWithLogitsLoss()
    best=-1;st=None;pat=0
    for ep in range(200):
        net.train()
        for bi in range(0,len(Xt),4096):
            opt.zero_grad(); lf(net(Xt[bi:bi+4096]).squeeze(1),yt[bi:bi+4096]).backward(); opt.step()
        net.eval()
        with torch.no_grad(): a=roc_auc_score(ye,torch.sigmoid(net(Xe).squeeze(1)).cpu().numpy())
        if a>best: best=a;st={k:v.clone() for k,v in net.state_dict().items()};pat=0
        else: pat+=1
        if pat>=12: break
    net.load_state_dict(st); net.eval()
    # predict ALL val rows (submissions need 5000), and score only the labelled subset
    Xall=torch.tensor(Xv).to(dev)
    with torch.no_grad():
        pall=torch.sigmoid(net(Xall).squeeze(1)).cpu().numpy()
    p=pall[lab]
    A=roc_auc_score(yv,p); T=tpr_at(0.01,p,yv)
    print("%-22s D=%6d  AUC=%.4f  TPR@1%%=%.4f  proxy=%.4f"%(tag,X.shape[1],A,T,0.5*(A+T)),flush=True)
    return A,T,pall,mv
print("baseline for reference: 512-tok mean on a similar ckpt ~0.910 AUC; 2048-tok mean previously 0.8598\n",flush=True)
# Re-run only the two winners from the completed ablation and emit their predictions.
# (The first run OOM'd on a 16GB V100 during the 73,728-dim combo, losing the file write.
#  Its measurements stand: mink20 beat mean on BOTH axes, maxk20 was worst.)
for tag,ps,out in [("mink20",["mink20"],"sub_sel_mink20.csv"),
                   ("mean+mink20",["mean","mink20"],"sub_sel_meanmink.csv")]:
    Xl=[load(p) for p in ps]
    A,T,pred,mvv=run([x[0] for x in Xl],[x[1] for x in Xl],tag)
    mvv[["sample_id"]].assign(membership_score=pred).to_csv(H+out,index=False)
    print("wrote",out,flush=True)
print("SELABLATE_DONE",flush=True)
