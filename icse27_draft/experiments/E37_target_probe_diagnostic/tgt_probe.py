"""Probe on TARGET-MODEL (starcoder2-3b) activations -- the Rule 5.d compliant baseline.

Rule 5.d: the membership signal must derive from the target model; foreign models are allowed
only to train/calibrate reference models. Our 0.77961 ensemble is entirely foreign-model
classifiers (Qwen/CodeLlama/DeepSeek), so we have never measured what a compliant attack scores.
Same probe recipe as qw3 (seed 0, 1024-unit MLP, same schedule) so the only change is the
backbone: starcoder2-3b instead of a fine-tuned Qwen-32B.
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, os
from sklearn.metrics import roc_auc_score
S="/scratch/25275311/"; H="/home/people/25275311/mia/"
dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")

def tpr_at_fpr(y,s,fpr=0.01):
    neg=np.sort(s[y==0])[::-1]; thr=neg[max(0,int(len(neg)*fpr)-1)]
    return float((s[y==1]>thr).mean())

parts=[S+"tgt3b_train%d.npy"%i for i in (0,1)]
for p in parts: assert os.path.exists(p), "missing "+p
Xtr=np.vstack([np.load(p) for p in parts]).astype(np.float32)
mtr=pd.concat([pd.read_csv(p.replace(".npy","_meta.csv")) for p in parts],ignore_index=True)
assert len(Xtr)==len(mtr),(len(Xtr),len(mtr))
ytr=(mtr["membership"]=="member").astype(np.float32).values
Xv=np.load(S+"tgt3b_val.npy").astype(np.float32)
mv=pd.read_csv(S+"tgt3b_val_meta.csv"); lab=mv["membership"].notna().values
yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
print("Xtr",Xtr.shape,"Xv",Xv.shape,flush=True)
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
print("\nTARGET-ONLY probe (starcoder2-3b): AUC=%.4f  TPR@1%%=%.4f  proxy=%.4f"%(A,T,0.5*(A+T)),flush=True)
print("foreign-model refs: qw3 .9302/.4033 | qwl .9314 | cl34 .8981 | dsft .9271",flush=True)
print("classic target attacks: TPR@1%% ~0.010-0.016",flush=True)
torch.save({"state":st,"mu":mu,"sd":sd,"D":D,"val_auc":A}, S+"probe_tgt3b.pt")
mv[["sample_id"]].assign(membership_score=pa).to_csv(H+"sub_tgt3b.csv",index=False)
print("TGTPROBE_DONE wrote sub_tgt3b.csv",flush=True)
