"""Probe hyper-parameter sweep + seed ensembling on the ft3 features.

Never tuned: every probe this project used hidden=1024, dropout=0.4, lr=1e-3, 1 hidden layer,
inherited from the very first experiment. ft3 is now the driver (val AUC 0.9094, and swapping it
in took the LB 0.70918 -> 0.73248), so tuning the probe on top of it compounds directly.

Reports AUC *and* TPR@1%FPR for every config, because those two have repeatedly moved in opposite
directions and only the pair predicts LB behaviour. The best config is then seed-ensembled
(seed ensembling took ft2 0.8943 -> 0.8996).
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, glob, itertools, json
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import rankdata
S="/scratch/25275311/"; H="/home/people/25275311/mia/"
dev=torch.device("cuda")
parts=sorted(glob.glob(S+"ft3act_train_*.npy"), key=lambda p:int(p.split("_")[-1].split(".")[0]))
X=np.vstack([np.load(p) for p in parts]).astype(np.float32)
meta=pd.concat([pd.read_csv(p.replace(".npy","_meta.csv")) for p in parts],ignore_index=True)
y=(meta["membership"]=="member").astype(np.float32).values
Xv=np.load(S+"ft3act_val.npy").astype(np.float32); mv=pd.read_csv(S+"ft3act_val_meta.csv")
lab=mv["membership"].notna().values; yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
mu=X.mean(0); sd=X.std(0)+1e-6; X=(X-mu)/sd; Xv=(Xv-mu)/sd
idx=np.random.RandomState(0).permutation(len(X)); cut=int(0.9*len(X))
tri,vai=idx[:cut],np.sort(idx[cut:])
Xt=torch.tensor(X[tri]).to(dev); yt=torch.tensor(y[tri]).to(dev)
Xe=torch.tensor(X[vai]).to(dev); ye=y[vai]
Xvl=torch.tensor(Xv[lab]).to(dev); Xall=torch.tensor(Xv).to(dev); D=X.shape[1]
def tpr_at(t,s,yy):
    f,tp,_=roc_curve(yy,s); ok=f<=t
    return float(tp[ok].max()) if ok.any() else 0.0
def build(hidden,drop,layers):
    mods=[nn.Linear(D,hidden),nn.ReLU(),nn.Dropout(drop)]
    for _ in range(layers-1): mods += [nn.Linear(hidden,hidden),nn.ReLU(),nn.Dropout(drop)]
    mods += [nn.Linear(hidden,1)]
    return nn.Sequential(*mods).to(dev)
def fit(hidden,drop,lr,wd,layers,seed):
    torch.manual_seed(seed)
    net=build(hidden,drop,layers)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd); lf=nn.BCEWithLogitsLoss()
    best=-1;st=None;pat=0
    for ep in range(200):
        net.train()
        for bi in range(0,len(Xt),4096):
            opt.zero_grad(); lf(net(Xt[bi:bi+4096]).squeeze(1),yt[bi:bi+4096]).backward(); opt.step()
        net.eval()
        with torch.no_grad(): p=torch.sigmoid(net(Xe).squeeze(1)).cpu().numpy()
        a=roc_auc_score(ye,p)
        if a>best: best=a;st={k:v.clone() for k,v in net.state_dict().items()};pat=0
        else: pat+=1
        if pat>=12: break
    net.load_state_dict(st); net.eval()
    with torch.no_grad():
        return (torch.sigmoid(net(Xvl).squeeze(1)).cpu().numpy(),
                torch.sigmoid(net(Xall).squeeze(1)).cpu().numpy())
GRID=[(h,d,lr,wd,L) for h in (1024,2048) for d in (0.2,0.4,0.6) for lr in (3e-4,1e-3)
      for wd in (1e-4,) for L in (1,2)]
print("configs:",len(GRID),"| baseline ft3 = AUC 0.9094 / TPR@1% 0.2629",flush=True)
rows=[]
for h,d,lr,wd,L in GRID:
    pl,_=fit(h,d,lr,wd,L,0)
    a=roc_auc_score(yv,pl); t=tpr_at(0.01,pl,yv)
    rows.append(((h,d,lr,wd,L),a,t))
    print("h=%-5d drop=%.1f lr=%.0e L=%d -> AUC %.4f TPR@1%% %.4f proxy %.4f"%(h,d,lr,L,a,t,0.5*(a+t)),flush=True)
rows.sort(key=lambda r:-(0.5*(r[1]+r[2])))
best_cfg=rows[0][0]
print("\nBEST by proxy:",best_cfg,"AUC %.4f TPR@1%% %.4f"%(rows[0][1],rows[0][2]),flush=True)
h,d,lr,wd,L=best_cfg
preds=[]
for seed in range(5):
    pl,pa=fit(h,d,lr,wd,L,seed); preds.append((pl,pa))
    print("  seed %d AUC %.4f TPR@1%% %.4f"%(seed,roc_auc_score(yv,pl),tpr_at(0.01,pl,yv)),flush=True)
ensl=np.mean([rankdata(p[0]) for p in preds],0); ensa=np.mean([rankdata(p[1]) for p in preds],0)
print("SEED-ENSEMBLE AUC %.4f TPR@1%% %.4f  (single ft3: 0.9094 / 0.2629)"
      %(roc_auc_score(yv,ensl),tpr_at(0.01,ensl,yv)),flush=True)
mv[["sample_id"]].assign(membership_score=ensa).to_csv(H+"sub_ft3tuned.csv",index=False)
json.dump({"best_cfg":list(best_cfg),"table":[[list(c),a,t] for c,a,t in rows]},open(S+"tune_probe.json","w"))
print("TUNE_DONE wrote sub_ft3tuned.csv",flush=True)
