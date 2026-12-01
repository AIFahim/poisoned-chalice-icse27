"""Feature-level fusion probe: concat FROZEN 15b activations with FINE-TUNED-backbone (ft2)
activations (24576 + 24576 = 49152 dims) and train one MLP on all 49k train.csv rows.

Score-level blending can only reweight two finished opinions; fusion lets the probe use
cross-backbone structure (e.g. 'frozen says X but the fine-tuned backbone disagrees'),
which is exactly the disagreement signal membership inference wants.
"""
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
S="/scratch/25275311/"; H="/home/people/25275311/mia/"
dev=torch.device("cuda")
print("loading...",flush=True)
# fill a preallocated array chunk-by-chunk: avoids holding full extra copies
Ztr=np.load(S+"act_trainfull_15b.npy",mmap_mode="r")
assert Ztr.shape==(49040,24576), Ztr.shape
Xtr=np.empty((49040,49152),np.float16)
for i in range(0,49040,4096): Xtr[i:i+4096,:24576]=Ztr[i:i+4096]
off=0
for i in range(4):
    c=np.load(S+f"ftact2_train_{i}.npy"); Xtr[off:off+len(c),24576:]=c; off+=len(c); del c
assert off==49040, off
Zv=np.load(S+"act_15b.npy"); Fv=np.load(S+"ftact2_val.npy")
Xv=np.concatenate([Zv,Fv],axis=1); del Zv,Fv
print("Xtr",Xtr.shape,Xtr.dtype,"Xv",Xv.shape,flush=True)
mtr=pd.read_csv(S+"act_trainfull_15b_meta.csv"); ytr=(mtr["membership"]=="member").astype(np.float32).values
mv=pd.read_csv(S+"act_15b_meta.csv"); lab=mv["membership"].notna().values
yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values

mu=np.zeros(Xtr.shape[1],np.float32); sd=np.zeros(Xtr.shape[1],np.float32)
for j in range(0,Xtr.shape[1],4096):
    b=Xtr[:,j:j+4096].astype(np.float32); mu[j:j+4096]=b.mean(0); sd[j:j+4096]=b.std(0)+1e-6
mu_t=torch.tensor(mu,device=dev); sd_t=torch.tensor(sd,device=dev)
idx=np.random.RandomState(0).permutation(len(Xtr)); cut=int(0.9*len(Xtr)); tri,vai=idx[:cut],idx[cut:]
vai=np.sort(vai)   # keep holdout globally sorted: eval chunks below must line up with ytr[vai]
D=Xtr.shape[1]
def batch(X,rows):
    return (torch.tensor(np.asarray(X[rows],dtype=np.float32),device=dev)-mu_t)/sd_t
torch.manual_seed(0)
net=nn.Sequential(nn.Linear(D,1024),nn.ReLU(),nn.Dropout(0.4),nn.Linear(1024,1)).to(dev)
opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4); lf=nn.BCEWithLogitsLoss()
yt=torch.tensor(ytr,device=dev)
best=-1;st=None;pat=0;BS=2048
for ep in range(200):
    net.train(); perm=np.random.RandomState(ep).permutation(tri)
    for bi in range(0,len(perm),BS):
        r=np.sort(perm[bi:bi+BS])
        opt.zero_grad(); l=lf(net(batch(Xtr,r)).squeeze(1),yt[r]); l.backward(); opt.step()
    net.eval(); ps=[]
    with torch.no_grad():
        for bi in range(0,len(vai),BS):
            r=vai[bi:bi+BS]; ps.append(torch.sigmoid(net(batch(Xtr,r)).squeeze(1)).cpu().numpy())
    ea=roc_auc_score(ytr[vai],np.concatenate(ps))
    if ea>best: best=ea;st={k:v.clone() for k,v in net.state_dict().items()};pat=0
    else: pat+=1
    print("ep %d holdout AUC %.4f (best %.4f)"%(ep,ea,best),flush=True)
    if pat>=12: break
net.load_state_dict(st); net.eval()
with torch.no_grad():
    ps=[]
    for bi in range(0,len(Xv),BS):
        r=np.arange(bi,min(bi+BS,len(Xv))); ps.append(torch.sigmoid(net(batch(Xv,r)).squeeze(1)).cpu().numpy())
newp=np.concatenate(ps)
va=roc_auc_score(yv,newp[lab])
print("FUSION probe val-labeled AUC=%.4f   (frozen49k=0.870, ft2=0.8943)"%va,flush=True)
torch.save({"state":st,"mu":mu,"sd":sd,"D":D,"val_auc":va}, S+"probe_fusion.pt")
nov=pd.read_csv(H+"sub_probe_probe.csv").set_index("sample_id")["membership_score"]
m=mv[["sample_id"]].copy(); m["new"]=newp
m=m.merge(nov.rename("nov"),left_on="sample_id",right_index=True)
rn=rankdata(m["new"]); rnov=rankdata(m["nov"])
def w(fn,a): m[["sample_id"]].assign(membership_score=np.asarray(a,float)).to_csv(H+fn,index=False)
w("sub_fus_pure.csv", m["new"].values)
for a in (50,55,58,60,62,65,70):
    w("sub_fus_nov%d.csv"%a, (a/100)*rn+(1-a/100)*rnov)
print("FUSION_DONE",flush=True)
