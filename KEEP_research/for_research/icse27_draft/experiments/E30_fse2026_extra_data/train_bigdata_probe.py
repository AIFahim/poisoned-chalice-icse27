"""Probe trained on 349k rows: our 49k + 300k deduped FSE-2026 rows, same ft3 backbone.

Data volume produced every step change in this project (2.5k->20k->49k took AUC .738->.843->.870)
and was still rising when we ran out of labels. FSE-2026 is last year's edition of the same
competition: 652k labelled rows, ungated, labels verified compatible (212/212 agreement on
overlapping files). All rows overlapping our train OR validation were removed before extraction.

Caveat being tested: FSE files are shorter (mean 3,195 vs 6,588 chars) and its member rate is
0.316 vs our 0.500 -- so this could help (more data, prior closer to val's 0.245) or hurt
(distribution shift). Both arms are trained here so the comparison is controlled.
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, glob
from sklearn.metrics import roc_auc_score, roc_curve
S="/scratch/25275311/"; H="/home/people/25275311/mia/"
dev=torch.device("cuda")
# --- ours (49k) ---
op=sorted(glob.glob(S+"ft3act_train_*.npy"), key=lambda p:int(p.split("_")[-1].split(".")[0]))
Xo=np.vstack([np.load(p) for p in op])
mo=pd.concat([pd.read_csv(p.replace(".npy","_meta.csv")) for p in op],ignore_index=True)
yo=(mo["membership"]=="member").astype(np.float32).values
# --- FSE (300k) ---
fp=sorted(glob.glob(S+"fseact_*.npy"), key=lambda p:int(p.split("_")[-1].split(".")[0]))
Xf=np.vstack([np.load(p) for p in fp])
mf=pd.concat([pd.read_csv(p.replace(".npy","_meta.csv")) for p in fp],ignore_index=True)
yf=(mf["membership"]=="member").astype(np.float32).values
assert len(Xf)==len(mf), (len(Xf),len(mf))
print("ours %s (member %.3f) | fse %s (member %.3f)"%(Xo.shape,yo.mean(),Xf.shape,yf.mean()),flush=True)
Xv=np.load(S+"ft3act_val.npy").astype(np.float32); mv=pd.read_csv(S+"ft3act_val_meta.csv")
lab=mv["membership"].notna().values; yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
def tpr_at(t,s,yy):
    f,tp,_=roc_curve(yy,s); ok=f<=t
    return float(tp[ok].max()) if ok.any() else 0.0
def train(X,y,tag):
    """X stays float16 in RAM; batches are cast on the GPU (349k x 24576 fp32 would be 34GB)."""
    mu=np.zeros(X.shape[1],np.float32); sd=np.zeros(X.shape[1],np.float32)
    for j in range(0,X.shape[1],4096):
        b=X[:,j:j+4096].astype(np.float32); mu[j:j+4096]=b.mean(0); sd[j:j+4096]=b.std(0)+1e-6
    mu_t=torch.tensor(mu,device=dev); sd_t=torch.tensor(sd,device=dev)
    def batch(A,rows): return (torch.tensor(np.asarray(A[rows],dtype=np.float32),device=dev)-mu_t)/sd_t
    idx=np.random.RandomState(0).permutation(len(X)); cut=int(0.9*len(X))
    tri,vai=idx[:cut],np.sort(idx[cut:])
    yt=torch.tensor(y,device=dev); BS=2048
    torch.manual_seed(0)
    net=nn.Sequential(nn.Linear(X.shape[1],1024),nn.ReLU(),nn.Dropout(0.4),nn.Linear(1024,1)).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4); lf=nn.BCEWithLogitsLoss()
    best=-1;st=None;pat=0
    for ep in range(60):
        net.train(); perm=np.random.RandomState(ep).permutation(tri)
        for bi in range(0,len(perm),BS):
            r=np.sort(perm[bi:bi+BS])
            opt.zero_grad(); lf(net(batch(X,r)).squeeze(1),yt[r]).backward(); opt.step()
        net.eval(); ps=[]
        with torch.no_grad():
            for bi in range(0,len(vai),BS): ps.append(torch.sigmoid(net(batch(X,vai[bi:bi+BS])).squeeze(1)).cpu().numpy())
        a=roc_auc_score(y[vai],np.concatenate(ps))
        if a>best: best=a;st={k:v.clone() for k,v in net.state_dict().items()};pat=0
        else: pat+=1
        print("  [%s] ep %d holdout %.4f (best %.4f)"%(tag,ep,a,best),flush=True)
        if pat>=8: break
    net.load_state_dict(st); net.eval()
    Xvn=(Xv-mu)/sd
    with torch.no_grad():
        pl=torch.sigmoid(net(torch.tensor(Xvn[lab]).to(dev)).squeeze(1)).cpu().numpy()
        pa=torch.sigmoid(net(torch.tensor(Xvn).to(dev)).squeeze(1)).cpu().numpy()
    A=roc_auc_score(yv,pl); T=tpr_at(0.01,pl,yv)
    print("RESULT %-10s n=%-7d AUC=%.4f TPR@1%%=%.4f proxy=%.4f   (ft3 baseline .9094/.2629)"
          %(tag,len(X),A,T,0.5*(A+T)),flush=True)
    return A,T,pa
# control arm: ours only, same code path (so any difference is the data, not the training loop)
A1,T1,_=train(Xo,yo,"ours-49k")
Xc=np.vstack([Xo,Xf]); yc=np.concatenate([yo,yf]); del Xo,Xf
A2,T2,pa=train(Xc,yc,"combined-349k")
print("\nDELTA from +300k FSE rows: AUC %+.4f  TPR@1%% %+.4f"%(A2-A1,T2-T1),flush=True)
mv[["sample_id"]].assign(membership_score=pa).to_csv(H+"sub_bigdata.csv",index=False)
print("BIGDATA_DONE wrote sub_bigdata.csv",flush=True)
