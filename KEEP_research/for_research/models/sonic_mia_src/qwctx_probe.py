"""Probe on FULL 49k of 2048-context activations -- same adapter, same probe recipe as qw3.

qw3 (512 ctx, 49k rows) gave AUC .9302 / TPR .4033. The 5-seed paired test at 14k rows showed
2048 beats 512 by AUC +0.0074 (se .0007) and proxy +0.029. This runs the identical probe recipe
(single seed 0, same architecture/schedule) on the full 49k at 2048, so context is the only
change versus qw3 and the output is directly substitutable in the blend.
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, glob, os
from sklearn.metrics import roc_auc_score
S="/scratch/25275311/"; H="/home/people/25275311/mia/"
dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")

def tpr_at_fpr(y,s,fpr=0.01):
    neg=np.sort(s[y==0])[::-1]; thr=neg[max(0,int(len(neg)*fpr)-1)]
    return float((s[y==1]>thr).mean())

parts=[S+"qwctx_train%d.npy"%i for i in (0,1,2)]
for p in parts: assert os.path.exists(p), "missing "+p
Xtr=np.vstack([np.load(p) for p in parts]).astype(np.float32)
mtr=pd.concat([pd.read_csv(p.replace(".npy","_meta.csv")) for p in parts],ignore_index=True)
assert len(Xtr)==len(mtr), (len(Xtr),len(mtr))
ytr=(mtr["membership"]=="member").astype(np.float32).values
Xv=np.load(S+"qwctx_val.npy").astype(np.float32)
mv=pd.read_csv(S+"qwctx_val_meta.csv"); lab=mv["membership"].notna().values
yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
print("Xtr",Xtr.shape,"Xv",Xv.shape,"pos-rate %.4f"%ytr.mean(),flush=True)
mu=Xtr.mean(0); sd=Xtr.std(0)+1e-6; Xtr=(Xtr-mu)/sd; Xv=(Xv-mu)/sd
idx=np.random.RandomState(0).permutation(len(Xtr)); cut=int(0.9*len(Xtr)); tri,vai=idx[:cut],idx[cut:]
Xt=torch.tensor(Xtr[tri]).to(dev); yt=torch.tensor(ytr[tri]).to(dev)
Xe=torch.tensor(Xtr[vai]).to(dev); ye=ytr[vai]
Xvl=torch.tensor(Xv[lab]).to(dev); Xall=torch.tensor(Xv).to(dev); D=Xtr.shape[1]
torch.manual_seed(0)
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
    if ep%10==0: print("ep",ep,"holdout %.4f (best %.4f)"%(ea,best),flush=True)
    if pat>=15: break
net.load_state_dict(st); net.eval()
with torch.no_grad():
    pl=torch.sigmoid(net(Xvl).squeeze(1)).cpu().numpy()
    pa=torch.sigmoid(net(Xall).squeeze(1)).cpu().numpy()
A=roc_auc_score(yv,pl); T=tpr_at_fpr(yv,pl)
print("\nQWCTX full-49k 2048ctx: AUC=%.4f  TPR@1%%=%.4f  proxy=%.4f"%(A,T,0.5*(A+T)),flush=True)
print("qw3 baseline (512ctx, 49k): AUC .9302  TPR .4033  proxy .6667",flush=True)
torch.save({"state":st,"mu":mu,"sd":sd,"D":D,"val_auc":A}, S+"probe_qwctx.pt")
mv[["sample_id"]].assign(membership_score=pa).to_csv(H+"sub_qwctx_pure.csv",index=False)
print("QWCTXPROBE_DONE wrote sub_qwctx_pure.csv",flush=True)
