"""Ablate pooling combinations on the rich (2048-token coverage) frozen-15b features.

Baseline to beat: 0.8698 -- the SAME frozen backbone at 512 tokens, mean-pool only.

The critical control is --pools mean: identical architecture and pooling to the baseline, differing
ONLY in coverage (2048 vs 512 tokens). That isolates the coverage effect from the pooling effect.
Anything beyond that (max/std/last) isolates the pooling effect on top.

One combo per invocation: each matrix is up to 49k x 98k float16 (~9.6GB), so building them all at
once would thrash. Poolings were saved separately precisely so this is cheap to slice.
"""
import argparse, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
ap=argparse.ArgumentParser()
ap.add_argument("--pools", required=True, help="comma list from mean,max,std,last")
ap.add_argument("--tag", default=None)
a=ap.parse_args()
POOLS=[p.strip() for p in a.pools.split(",")]
tag=a.tag or "_".join(POOLS)
S="/scratch/25275311/"; H="/home/people/25275311/mia/"
dev=torch.device("cuda")
TRAIN_PARTS=[f"{S}rich_train_{i}" for i in range(3)]

# ---- row alignment: rich chunks must reproduce train.csv order exactly ----
mtr=pd.concat([pd.read_csv(p+"_meta.csv") for p in TRAIN_PARTS], ignore_index=True)
ref=pd.read_csv(S+"act_trainfull_15b_meta.csv")
assert len(mtr)==len(ref)==49040, (len(mtr),len(ref))
assert (mtr["sample_id"].values==ref["sample_id"].values).all(), "row order mismatch vs frozen features"
ytr=(mtr["membership"]=="member").astype(np.float32).values
mv=pd.read_csv(S+"rich_val_meta.csv")
lab=mv["membership"].notna().values
yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values

W=24576
def build(parts, n):
    X=np.empty((n, W*len(POOLS)), np.float16)
    for k,p in enumerate(POOLS):
        off=0
        for part in parts:
            c=np.load(f"{part}_{p}.npy", mmap_mode="r")
            X[off:off+len(c), k*W:(k+1)*W]=c
            off+=len(c)
        assert off==n,(off,n)
    return X
Xtr=build(TRAIN_PARTS,49040)
Xv =build([S+"rich_val"],5000)
D=Xtr.shape[1]
print(f"pools={POOLS} D={D} Xtr={Xtr.shape} Xv={Xv.shape}",flush=True)

mu=np.zeros(D,np.float32); sd=np.zeros(D,np.float32)
for j in range(0,D,4096):
    b=Xtr[:,j:j+4096].astype(np.float32); mu[j:j+4096]=b.mean(0); sd[j:j+4096]=b.std(0)+1e-6
mu_t=torch.tensor(mu,device=dev); sd_t=torch.tensor(sd,device=dev)
idx=np.random.RandomState(0).permutation(49040); cut=int(0.9*49040)
tri,vai=idx[:cut],np.sort(idx[cut:])       # sorted holdout: eval chunks must align with ytr[vai]
def batch(X,rows): return (torch.tensor(np.asarray(X[rows],dtype=np.float32),device=dev)-mu_t)/sd_t
torch.manual_seed(0)
net=nn.Sequential(nn.Linear(D,1024),nn.ReLU(),nn.Dropout(0.4),nn.Linear(1024,1)).to(dev)
opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4); lf=nn.BCEWithLogitsLoss()
yt=torch.tensor(ytr,device=dev); BS=2048
best=-1;st=None;pat=0
for ep in range(200):
    net.train(); perm=np.random.RandomState(ep).permutation(tri)
    for bi in range(0,len(perm),BS):
        r=np.sort(perm[bi:bi+BS])
        opt.zero_grad(); l=lf(net(batch(Xtr,r)).squeeze(1),yt[r]); l.backward(); opt.step()
    net.eval(); ps=[]
    with torch.no_grad():
        for bi in range(0,len(vai),BS): ps.append(torch.sigmoid(net(batch(Xtr,vai[bi:bi+BS])).squeeze(1)).cpu().numpy())
    ea=roc_auc_score(ytr[vai],np.concatenate(ps))
    if ea>best: best=ea;st={k:v.clone() for k,v in net.state_dict().items()};pat=0
    else: pat+=1
    if ep%5==0: print("  ep %d holdout %.4f (best %.4f)"%(ep,ea,best),flush=True)
    if pat>=12: break
net.load_state_dict(st); net.eval()
with torch.no_grad():
    ps=[]
    for bi in range(0,len(Xv),BS):
        r=np.arange(bi,min(bi+BS,len(Xv))); ps.append(torch.sigmoid(net(batch(Xv,r)).squeeze(1)).cpu().numpy())
p=np.concatenate(ps)
va=roc_auc_score(yv,p[lab])
print("RESULT pools=%-22s D=%6d  val AUC=%.4f   (baseline 512tok/mean = 0.8698)"%(",".join(POOLS),D,va),flush=True)
torch.save({"state":st,"mu":mu,"sd":sd,"D":D,"pools":POOLS,"val_auc":va}, f"{S}probe_rich_{tag}.pt")
mv[["sample_id"]].assign(membership_score=p).to_csv(f"{H}sub_rich_{tag}.csv",index=False)
print("ABLATE_DONE",tag,flush=True)
