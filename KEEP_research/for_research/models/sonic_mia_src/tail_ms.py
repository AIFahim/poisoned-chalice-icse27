"""Multi-seed, 4-arm test: does the TAIL LOSS help once epoch-selection is held fixed?

The single-seed sweep confounded two changes. lam=0 (BCE) selecting on holdout TPR scored
proxy .6481 vs qw3's .6667 -- so selecting on TPR *hurts* by ~.019, and lam=2's apparent win
(.6762) was partly just undoing that. Arms:
  A  bce  + auc-select   (= the qw3 recipe, control)
  B  bce  + tpr-select   (isolates selection)
  C  tail + tpr-select   (the sweep's best config)
  D  tail + auc-select   (tail objective WITHOUT the noisy selection)
Paired over 5 seeds, same splits per seed across arms.
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, glob
from sklearn.metrics import roc_auc_score
S="/scratch/25275311/"
dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
NS=5; ALPHA=0.02; LAM=2.0; MARGIN=1.0

def tpr_at_fpr(y,s,fpr=0.01):
    neg=np.sort(s[y==0])[::-1]; thr=neg[max(0,int(len(neg)*fpr)-1)]
    return float((s[y==1]>thr).mean())

parts=sorted(glob.glob(S+"qw3act_train_*.npy"), key=lambda p:int(p.split("_")[-1].split(".")[0]))
Xtr=np.vstack([np.load(p) for p in parts]).astype(np.float32)
mtr=pd.concat([pd.read_csv(p.replace(".npy","_meta.csv")) for p in parts],ignore_index=True)
ytr=(mtr["membership"]=="member").astype(np.float32).values
Xv=np.load(S+"qw3act_val.npy").astype(np.float32)
mv=pd.read_csv(S+"qw3act_val_meta.csv"); lab=mv["membership"].notna().values
yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
mu=Xtr.mean(0); sd=Xtr.std(0)+1e-6; Xtr=(Xtr-mu)/sd; Xv=(Xv-mu)/sd
Xvl=torch.tensor(Xv[lab]).to(dev); D=Xtr.shape[1]
print("Xtr",Xtr.shape,flush=True)
bce=nn.BCEWithLogitsLoss()

def tail_term(sc, lb):
    pos=sc[lb>0.5]; neg=sc[lb<0.5]
    if pos.numel()==0 or neg.numel()==0: return sc.sum()*0.0
    k=max(1,int(ALPHA*neg.numel()))
    hard,_=torch.topk(neg,k)
    return torch.clamp(MARGIN-(pos.unsqueeze(1)-hard.unsqueeze(0)),min=0).mean()

def run(seed, use_tail, select):
    idx=np.random.RandomState(seed).permutation(len(Xtr)); cut=int(0.9*len(Xtr))
    tri,vai=idx[:cut],idx[cut:]
    Xt=torch.tensor(Xtr[tri]).to(dev); yt=torch.tensor(ytr[tri]).to(dev)
    Xe=torch.tensor(Xtr[vai]).to(dev); ye=ytr[vai]
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(D,1024),nn.ReLU(),nn.Dropout(0.4),nn.Linear(1024,1)).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4)
    best=-1; st=None; pat=0
    for ep in range(200):
        net.train()
        for bi in range(0,len(Xt),4096):
            xb,yb=Xt[bi:bi+4096],yt[bi:bi+4096]
            opt.zero_grad(); sc=net(xb).squeeze(1)
            loss=bce(sc,yb)+(LAM*tail_term(sc,yb) if use_tail else 0.0)
            loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): p=torch.sigmoid(net(Xe).squeeze(1)).cpu().numpy()
        m=roc_auc_score(ye,p) if select=="auc" else tpr_at_fpr(ye,p)
        if m>best: best=m; st={k:v.clone() for k,v in net.state_dict().items()}; pat=0
        else: pat+=1
        if pat>=20: break
    net.load_state_dict(st); net.eval()
    with torch.no_grad(): pl=torch.sigmoid(net(Xvl).squeeze(1)).cpu().numpy()
    del Xt,yt,Xe; torch.cuda.empty_cache()
    return roc_auc_score(yv,pl), tpr_at_fpr(yv,pl)

ARMS=[("A bce+auc",False,"auc"),("B bce+tpr",False,"tpr"),
      ("C tail+tpr",True,"tpr"),("D tail+auc",True,"auc")]
res={n:{"a":[],"t":[]} for n,_,_ in ARMS}
for s in range(NS):
    for n,ut,sel in ARMS:
        a,t=run(s,ut,sel); res[n]["a"].append(a); res[n]["t"].append(t)
        print("seed %d  %-11s AUC=%.4f TPR=%.4f proxy=%.4f"%(s,n,a,t,0.5*(a+t)),flush=True)
print("\n=== means over %d seeds ==="%NS,flush=True)
for n,_,_ in ARMS:
    a=np.array(res[n]["a"]); t=np.array(res[n]["t"])
    print("%-11s AUC %.4f+-%.4f  TPR %.4f+-%.4f  proxy %.4f"%(n,a.mean(),a.std(),t.mean(),t.std(),0.5*(a.mean()+t.mean())),flush=True)
base=np.array(res["A bce+auc"]["t"]); baseA=np.array(res["A bce+auc"]["a"])
print("\n=== paired vs arm A (control) ===",flush=True)
for n,_,_ in ARMS[1:]:
    dt=np.array(res[n]["t"])-base; da=np.array(res[n]["a"])-baseA
    seT=dt.std(ddof=1)/np.sqrt(NS); seA=da.std(ddof=1)/np.sqrt(NS)
    print("%-11s dAUC %+.4f (se %.4f) %-5s | dTPR %+.4f (se %.4f) %-5s | dproxy %+.4f"%(
        n,da.mean(),seA,"REAL" if abs(da.mean())>2*seA else "noise",
        dt.mean(),seT,"REAL" if abs(dt.mean())>2*seT else "noise",0.5*(da.mean()+dt.mean())),flush=True)
print("TAILMS_DONE",flush=True)
