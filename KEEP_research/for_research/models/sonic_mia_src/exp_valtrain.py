"""A: add the 2,500 labeled VALIDATION rows to the probe's training set.

Hypothesis: the leaderboard scores the other 2,500 rows of validation.csv, but ft2/fusion/p49k are
trained only on train.csv. The weak 2.5k "novelty" probe (AUC 0.738) has held a 32-40% blend share
since LB 0.600 -- possibly not because it is "novel" but because it is the only component trained
on data from the TEST distribution. If so, a strong probe given those rows should beat everything.

Honest evaluation: training on the labeled val rows makes the usual val AUC meaningless (that is
exactly the leak that made the novelty probe read 1.000). So we split the 2,500 in half: fit on
49k + half, score the held-out half. Then refit on 49k + all 2,500 for the actual submission.
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, glob
from sklearn.metrics import roc_auc_score, roc_curve
S="/scratch/25275311/"; H="/home/people/25275311/mia/"
dev=torch.device("cuda")
parts=sorted(glob.glob(S+"ftact2_train_*.npy"), key=lambda p:int(p.split("_")[-1].split(".")[0]))
Xtr=np.vstack([np.load(p) for p in parts]).astype(np.float32)
mtr=pd.concat([pd.read_csv(p.replace(".npy","_meta.csv")) for p in parts],ignore_index=True)
ytr=(mtr["membership"]=="member").astype(np.float32).values
Xv=np.load(S+"ftact2_val.npy").astype(np.float32); mv=pd.read_csv(S+"ftact2_val_meta.csv")
lab=np.where(mv["membership"].notna().values)[0]
yv_all=np.where(mv["membership"].values=="member",1.0,0.0).astype(np.float32)
print("train",Xtr.shape,"val",Xv.shape,"labeled val rows",len(lab),flush=True)
mu=Xtr.mean(0); sd=Xtr.std(0)+1e-6
Xtr=(Xtr-mu)/sd; Xv=(Xv-mu)/sd
def tpr_at(t,s,y):
    f,tp,_=roc_curve(y,s); ok=f<=t
    return float(tp[ok].max()) if ok.any() else 0.0
def fit(Xa,ya,seed=0,epochs=200):
    torch.manual_seed(seed)
    n=len(Xa); idx=np.random.RandomState(seed).permutation(n); cut=int(0.9*n)
    tri,vai=idx[:cut],np.sort(idx[cut:])
    Xt=torch.tensor(Xa[tri]).to(dev); yt=torch.tensor(ya[tri]).to(dev)
    Xe=torch.tensor(Xa[vai]).to(dev); ye=ya[vai]
    net=nn.Sequential(nn.Linear(Xa.shape[1],1024),nn.ReLU(),nn.Dropout(0.4),nn.Linear(1024,1)).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4); lf=nn.BCEWithLogitsLoss()
    best=-1;st=None;pat=0
    for ep in range(epochs):
        net.train()
        for bi in range(0,len(Xt),4096):
            opt.zero_grad(); l=lf(net(Xt[bi:bi+4096]).squeeze(1),yt[bi:bi+4096]); l.backward(); opt.step()
        net.eval()
        with torch.no_grad(): ea=roc_auc_score(ye,torch.sigmoid(net(Xe).squeeze(1)).cpu().numpy())
        if ea>best: best=ea;st={k:v.clone() for k,v in net.state_dict().items()};pat=0
        else: pat+=1
        if pat>=15: break
    net.load_state_dict(st); net.eval(); return net,st
def pred(net,X):
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(X).to(dev)).squeeze(1)).cpu().numpy()

# --- honest half/half check ---
rs=np.random.RandomState(0); perm=rs.permutation(len(lab))
A,B=lab[perm[:len(lab)//2]], lab[perm[len(lab)//2:]]
netA,_=fit(np.vstack([Xtr,Xv[A]]), np.concatenate([ytr,yv_all[A]]))
pB=pred(netA,Xv[B]); yB=yv_all[B]
aucB, tprB = roc_auc_score(yB,pB), tpr_at(0.01,pB,yB)
# control: same architecture, train.csv only, scored on the same held-out half
netC,_=fit(Xtr,ytr)
pC=pred(netC,Xv[B])
aucC, tprC = roc_auc_score(yB,pC), tpr_at(0.01,pC,yB)
print("HELDOUT-HALF  with-val-rows: AUC=%.4f TPR@1%%=%.4f  |  train.csv-only: AUC=%.4f TPR@1%%=%.4f"
      %(aucB,tprB,aucC,tprC),flush=True)
print("RESULT_A delta_auc=%+.4f delta_tpr=%+.4f"%(aucB-aucC,tprB-tprC),flush=True)

# --- final model on 49k + all 2,500 labeled, for submission ---
netF,stF=fit(np.vstack([Xtr,Xv[lab]]), np.concatenate([ytr,yv_all[lab]]))
pall=pred(netF,Xv)
torch.save({"state":stF,"mu":mu,"sd":sd,"D":Xtr.shape[1],
            "heldout_auc":aucB,"heldout_tpr1":tprB,"ctrl_auc":aucC,"ctrl_tpr1":tprC},
           S+"probe_valtrain.pt")
mv[["sample_id"]].assign(membership_score=pall).to_csv(H+"sub_valtrain.csv",index=False)
print("EXP_A_DONE",flush=True)
