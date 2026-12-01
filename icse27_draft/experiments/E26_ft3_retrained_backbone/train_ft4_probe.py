"""Probe on FINE-TUNED-backbone activations, full 49k train.csv. Blends + weight sweep."""
import numpy as np, pandas as pd, torch, torch.nn as nn, glob
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
S="/scratch/25275311/"; H="/home/people/25275311/mia/"
dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
parts=sorted(glob.glob(S+"ft4act_train_*.npy"), key=lambda p:int(p.split("_")[-1].split(".")[0]))
print("train parts:",parts,flush=True)
Xtr=np.vstack([np.load(p) for p in parts]).astype(np.float32)
mtr=pd.concat([pd.read_csv(p.replace(".npy","_meta.csv")) for p in parts],ignore_index=True)
assert len(Xtr)==len(mtr), (len(Xtr),len(mtr))
ytr=(mtr["membership"]=="member").astype(np.float32).values
Xv=np.load(S+"ft4act_val.npy").astype(np.float32)
mv=pd.read_csv(S+"ft4act_val_meta.csv"); lab=mv["membership"].notna().values
yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
print("Xtr",Xtr.shape,"Xv",Xv.shape,"pos-rate",ytr.mean(),flush=True)
mu=Xtr.mean(0); sd=Xtr.std(0)+1e-6; Xtr=(Xtr-mu)/sd; Xv=(Xv-mu)/sd
idx=np.random.RandomState(0).permutation(len(Xtr)); cut=int(0.9*len(Xtr)); tri,vai=idx[:cut],idx[cut:]
Xt=torch.tensor(Xtr[tri]).to(dev); yt=torch.tensor(ytr[tri]).to(dev)
Xe=torch.tensor(Xtr[vai]).to(dev); ye=ytr[vai]
Xvl=torch.tensor(Xv[lab]).to(dev); Xall=torch.tensor(Xv).to(dev); D=Xtr.shape[1]
torch.manual_seed(0); net=nn.Sequential(nn.Linear(D,1024),nn.ReLU(),nn.Dropout(0.4),nn.Linear(1024,1)).to(dev)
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
    if ep%10==0: print("ep",ep,"holdout AUC %.4f (best %.4f)"%(ea,best),flush=True)
    if pat>=15: break
net.load_state_dict(st); net.eval()
with torch.no_grad():
    va=roc_auc_score(yv,torch.sigmoid(net(Xvl).squeeze(1)).cpu().numpy())
    newp=torch.sigmoid(net(Xall).squeeze(1)).cpu().numpy()
print("FT2 probe val-labeled AUC=%.4f  (frozen 49k probe=0.870, ft-ckpt500 20k probe=0.8467)"%va,flush=True)
torch.save({"state":st,"mu":mu,"sd":sd,"D":D,"val_auc":va}, S+"probe_ft4.pt")
nov=pd.read_csv(H+"sub_probe_probe.csv").set_index("sample_id")["membership_score"]
bst=pd.read_csv(H+"sub_full_w60.csv").set_index("sample_id")["membership_score"]
pure=pd.read_csv(H+"sub_full_pure.csv").set_index("sample_id")["membership_score"]
m=mv[["sample_id"]].copy(); m["new"]=newp
m=(m.merge(nov.rename("nov"),left_on="sample_id",right_index=True)
     .merge(bst.rename("best"),left_on="sample_id",right_index=True)
     .merge(pure.rename("pure"),left_on="sample_id",right_index=True))
rn=rankdata(m["new"]); rnov=rankdata(m["nov"]); rbest=rankdata(m["best"]); rpure=rankdata(m["pure"])
def w(fn,arr): m[["sample_id"]].assign(membership_score=np.asarray(arr,float)).to_csv(H+fn,index=False)
w("sub_ft4_pure.csv", m["new"].values)
for a in (0.10,0.15,0.20,0.30):
    w("sub_ft4_addbest%d.csv"%int(a*100), a*rn+(1-a)*rbest)
for a in (0.50,0.60,0.70):
    w("sub_ft4_nov%d.csv"%int(a*100), a*rn+(1-a)*rnov)
# 3-way: ft probe + frozen-49k probe (AUC) + novelty probe
for a,b in ((0.30,0.40),(0.35,0.30),(0.40,0.25)):
    w("sub_ft4_tri%d_%d.csv"%(int(a*100),int(b*100)), a*rn+b*rpure+(1-a-b)*rnov)
print("FT2PROBE_DONE wrote sub_ft4_*.csv",flush=True)
