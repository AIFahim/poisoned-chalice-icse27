"""C: cross-model FEATURE fusion -- StarCoder2-15b (frozen) concatenated with Mellum-4B.

Score-level blending of Mellum failed today (r=0.81 with the driver, every weight lost). But
feature-level fusion is a different operation: it lets the probe learn where two model families
DISAGREE, rather than reweighting two finished opinions. That distinction is not hypothetical --
concatenating frozen (+) fine-tuned features produced the `fusion` probe, which carries 78% of our
current winning driver. Here the two towers are genuinely different architectures, tokenizers and
training corpora, so there is more disagreement to exploit than same-backbone re-pooling had.
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, glob
from sklearn.metrics import roc_auc_score, roc_curve
S="/scratch/25275311/"; H="/home/people/25275311/mia/"
dev=torch.device("cuda")
Z=np.load(S+"act_trainfull_15b.npy",mmap_mode="r")            # 49040 x 24576
mz=pd.read_csv(S+"act_trainfull_15b_meta.csv")
mparts=sorted(glob.glob(S+"mel_train_*.npy"), key=lambda p:int(p.split("_")[-1].split(".")[0]))
mm=pd.concat([pd.read_csv(p.replace(".npy","_meta.csv")) for p in mparts],ignore_index=True)
assert (mz["sample_id"].values==mm["sample_id"].values).all(), "15b/Mellum row order mismatch"
W1,W2=24576,12288
X=np.empty((49040,W1+W2),np.float16)
for i in range(0,49040,4096): X[i:i+4096,:W1]=Z[i:i+4096]
off=0
for p in mparts:
    c=np.load(p); X[off:off+len(c),W1:]=c; off+=len(c)
assert off==49040,off
y=(mz["membership"]=="member").astype(np.float32).values
Xv=np.concatenate([np.load(S+"act_15b.npy"),np.load(S+"mel_val.npy")],axis=1)
mv=pd.read_csv(S+"act_15b_meta.csv"); lab=mv["membership"].notna().values
yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
print("X",X.shape,"Xv",Xv.shape,flush=True)
D=X.shape[1]
mu=np.zeros(D,np.float32); sd=np.zeros(D,np.float32)
for j in range(0,D,4096):
    b=X[:,j:j+4096].astype(np.float32); mu[j:j+4096]=b.mean(0); sd[j:j+4096]=b.std(0)+1e-6
mu_t=torch.tensor(mu,device=dev); sd_t=torch.tensor(sd,device=dev)
def batch(A,rows): return (torch.tensor(np.asarray(A[rows],dtype=np.float32),device=dev)-mu_t)/sd_t
def tpr_at(t,s,yy):
    f,tp,_=roc_curve(yy,s); ok=f<=t
    return float(tp[ok].max()) if ok.any() else 0.0
idx=np.random.RandomState(0).permutation(49040); cut=int(0.9*49040)
tri,vai=idx[:cut],np.sort(idx[cut:])
torch.manual_seed(0)
net=nn.Sequential(nn.Linear(D,1024),nn.ReLU(),nn.Dropout(0.4),nn.Linear(1024,1)).to(dev)
opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4); lf=nn.BCEWithLogitsLoss()
yt=torch.tensor(y,device=dev); BS=2048
best=-1;st=None;pat=0
for ep in range(200):
    net.train(); perm=np.random.RandomState(ep).permutation(tri)
    for bi in range(0,len(perm),BS):
        r=np.sort(perm[bi:bi+BS])
        opt.zero_grad(); l=lf(net(batch(X,r)).squeeze(1),yt[r]); l.backward(); opt.step()
    net.eval(); ps=[]
    with torch.no_grad():
        for bi in range(0,len(vai),BS): ps.append(torch.sigmoid(net(batch(X,vai[bi:bi+BS])).squeeze(1)).cpu().numpy())
    ea=roc_auc_score(y[vai],np.concatenate(ps))
    if ea>best: best=ea;st={k:v.clone() for k,v in net.state_dict().items()};pat=0
    else: pat+=1
    if ep%10==0: print("  ep %d holdout %.4f (best %.4f)"%(ep,ea,best),flush=True)
    if pat>=12: break
net.load_state_dict(st); net.eval()
with torch.no_grad():
    ps=[]
    for bi in range(0,len(Xv),BS):
        r=np.arange(bi,min(bi+BS,len(Xv))); ps.append(torch.sigmoid(net(batch(Xv,r)).squeeze(1)).cpu().numpy())
p=np.concatenate(ps)
auc=roc_auc_score(yv,p[lab]); t1=tpr_at(0.01,p[lab],yv)
print("RESULT_C xmodel-fusion(15b+Mellum) AUC=%.4f TPR@1%%=%.4f  (15b-only .8698/.3110, ft2 .8943/.3396)"%(auc,t1),flush=True)
torch.save({"state":st,"mu":mu,"sd":sd,"D":D,"auc":auc,"tpr1":t1},S+"probe_xmodel.pt")
mv[["sample_id"]].assign(membership_score=p).to_csv(H+"sub_xmodel.csv",index=False)
print("EXP_C_DONE",flush=True)
