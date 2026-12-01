"""GPU probe: train a neural classifier (PyTorch, CUDA) on train.csv activations, test on
validation-labeled, submit. Uses the Sonic GPU for training."""
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
dev=torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device",dev,flush=True)
Xtr=np.load("/scratch/25275311/act_train_15b.npy").astype(np.float32)
mtr=pd.read_csv("/scratch/25275311/act_train_15b_meta.csv"); ytr=(mtr["membership"]=="member").astype(np.float32).values
Xv=np.load("/scratch/25275311/act_15b.npy").astype(np.float32)
mv=pd.read_csv("/scratch/25275311/act_15b_meta.csv"); lab=mv["membership"].notna().values
yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
mu=Xtr.mean(0); sd=Xtr.std(0)+1e-6
Xtr=(Xtr-mu)/sd; Xv=(Xv-mu)/sd
# internal train/val split for early stopping
n=len(Xtr); idx=np.random.RandomState(0).permutation(n); cut=int(0.9*n)
tri,vai=idx[:cut],idx[cut:]
Xt=torch.tensor(Xtr[tri]).to(dev); yt=torch.tensor(ytr[tri]).to(dev)
Xe=torch.tensor(Xtr[vai]).to(dev); ye=ytr[vai]
Xvl=torch.tensor(Xv[lab]).to(dev); Xall=torch.tensor(Xv).to(dev)
D=Xtr.shape[1]
def run(hidden, wd, drop, tag):
    torch.manual_seed(0)
    if hidden: net=nn.Sequential(nn.Linear(D,hidden),nn.ReLU(),nn.Dropout(drop),nn.Linear(hidden,1)).to(dev)
    else:      net=nn.Linear(D,1).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=wd); lossf=nn.BCEWithLogitsLoss()
    best_e=-1; best_state=None; patience=0
    for ep in range(200):
        net.train(); opt.zero_grad()
        for bi in range(0,len(Xt),4096):
            xb=Xt[bi:bi+4096]; yb=yt[bi:bi+4096]
            opt.zero_grad(); loss=lossf(net(xb).squeeze(1),yb); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): ea=roc_auc_score(ye, torch.sigmoid(net(Xe).squeeze(1)).cpu().numpy())
        if ea>best_e: best_e=ea; best_state={k:v.clone() for k,v in net.state_dict().items()}; patience=0
        else: patience+=1
        if patience>=15: break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        va=roc_auc_score(yv, torch.sigmoid(net(Xvl).squeeze(1)).cpu().numpy())
        allp=torch.sigmoid(net(Xall).squeeze(1)).cpu().numpy()
    print("  %-16s val-labeled AUC=%.4f (inner-es %.4f)"%(tag,va,best_e),flush=True)
    return va, allp
best=None
for hidden,wd,drop,tag in [(0,1e-3,0,"linear"),(0,1e-2,0,"linear wd=1e-2"),(512,1e-4,0.3,"MLP512"),(1024,1e-4,0.4,"MLP1024")]:
    va,allp=run(hidden,wd,drop,tag)
    if best is None or va>best[0]: best=(va,allp,tag)
print("BEST %s val AUC=%.4f (2500-row probe 0.738 -> LB 0.517)"%(best[2],round(best[0],4)),flush=True)
if best[0]>0.742:
    out=mv[["sample_id"]].copy(); out["membership_score"]=best[1]
    out.to_csv("/home/people/25275311/mia/sub_gpuprobe.csv",index=False)
    print(">>> GPU probe + more data helps -> wrote sub_gpuprobe.csv (SUBMIT)",flush=True)
else: print(">>> no gain",flush=True)
