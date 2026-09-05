import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
Xtr=np.load("/scratch/25275311/ftact_train.npy").astype(np.float32)
mtr=pd.read_csv("/scratch/25275311/ftact_train_meta.csv"); ytr=(mtr["membership"]=="member").astype(np.float32).values
Xv=np.load("/scratch/25275311/ftact_val.npy").astype(np.float32)
mv=pd.read_csv("/scratch/25275311/ftact_val_meta.csv"); lab=mv["membership"].notna().values
yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
mu=Xtr.mean(0); sd=Xtr.std(0)+1e-6; Xtr=(Xtr-mu)/sd; Xv=(Xv-mu)/sd
idx=np.random.RandomState(0).permutation(len(Xtr)); cut=int(0.9*len(Xtr)); tri,vai=idx[:cut],idx[cut:]
Xt=torch.tensor(Xtr[tri]).to(dev); yt=torch.tensor(ytr[tri]).to(dev); Xe=torch.tensor(Xtr[vai]).to(dev); ye=ytr[vai]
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
    if pat>=15: break
net.load_state_dict(st); net.eval()
with torch.no_grad():
    va=roc_auc_score(yv,torch.sigmoid(net(Xvl).squeeze(1)).cpu().numpy())
    newp=torch.sigmoid(net(Xall).squeeze(1)).cpu().numpy()
print("FT-backbone probe val-labeled AUC=%.4f (frozen-backbone 49k probe was 0.870)"%va,flush=True)
nov=pd.read_csv("/home/people/25275311/mia/sub_probe_probe.csv").set_index("sample_id")["membership_score"]  # high-novelty probe
best=pd.read_csv("/home/people/25275311/mia/sub_full_w60.csv").set_index("sample_id")["membership_score"]      # our current #1 (LB 0.635)
m=mv.copy(); m["new"]=newp
m=m.merge(nov.rename("nov"),left_on="sample_id",right_index=True).merge(best.rename("best"),left_on="sample_id",right_index=True)
rn=rankdata(m["new"]); rnov=rankdata(m["nov"]); rbest=rankdata(m["best"])
def w(fn,arr): m[["sample_id"]].assign(membership_score=np.asarray(arr,float)).to_csv("/home/people/25275311/mia/"+fn,index=False)
w("sub_ftprobe_pure.csv", newp)                       # 1) ft-probe alone
w("sub_ftprobe_nov60.csv", 0.6*rn+0.4*rnov)           # 2) ft-probe + novelty (0.635 recipe, ft features)
w("sub_ftprobe_addbest20.csv", 0.2*rn+0.8*rbest)      # 3a) small ft add into our #1
w("sub_ftprobe_addbest35.csv", 0.35*rn+0.65*rbest)    # 3b) bigger ft add into our #1
print("wrote sub_ftprobe_pure / nov60 / addbest20 / addbest35",flush=True)
