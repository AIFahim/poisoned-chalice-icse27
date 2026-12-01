import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
dev=torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device",dev,flush=True)
Xtr=np.load("/scratch/25275311/act_trainfull_15b.npy").astype(np.float32)
mtr=pd.read_csv("/scratch/25275311/act_trainfull_15b_meta.csv"); ytr=(mtr["membership"]=="member").astype(np.float32).values
Xv=np.load("/scratch/25275311/act_15b.npy").astype(np.float32)
mv=pd.read_csv("/scratch/25275311/act_15b_meta.csv"); lab=mv["membership"].notna().values
yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
print("train",Xtr.shape,flush=True)
mu=Xtr.mean(0); sd=Xtr.std(0)+1e-6; Xtr=(Xtr-mu)/sd; Xv=(Xv-mu)/sd
idx=np.random.RandomState(0).permutation(len(Xtr)); cut=int(0.92*len(Xtr)); tri,vai=idx[:cut],idx[cut:]
Xt=torch.tensor(Xtr[tri]).to(dev); yt=torch.tensor(ytr[tri]).to(dev); Xe=torch.tensor(Xtr[vai]).to(dev); ye=ytr[vai]
Xvl=torch.tensor(Xv[lab]).to(dev); Xall=torch.tensor(Xv).to(dev); D=Xtr.shape[1]
torch.manual_seed(0)
net=nn.Sequential(nn.Linear(D,1024),nn.ReLU(),nn.Dropout(0.4),nn.Linear(1024,1)).to(dev)
opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4); lossf=nn.BCEWithLogitsLoss()
best=-1;st=None;pat=0
for ep in range(200):
    net.train()
    for bi in range(0,len(Xt),4096):
        opt.zero_grad(); loss=lossf(net(Xt[bi:bi+4096]).squeeze(1),yt[bi:bi+4096]); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): ea=roc_auc_score(ye,torch.sigmoid(net(Xe).squeeze(1)).cpu().numpy())
    if ea>best: best=ea;st={k:v.clone() for k,v in net.state_dict().items()};pat=0
    else: pat+=1
    if pat>=15: break
net.load_state_dict(st); net.eval()
with torch.no_grad():
    va=roc_auc_score(yv,torch.sigmoid(net(Xvl).squeeze(1)).cpu().numpy())
    newp=torch.sigmoid(net(Xall).squeeze(1)).cpu().numpy()
print("49k MLP val-labeled AUC=%.4f (20k was 0.843)"%va,flush=True)
# blend with original high-novelty probe
old=pd.read_csv("/home/people/25275311/mia/sub_probe_probe.csv").set_index("sample_id")["membership_score"]
mv2=mv.copy(); mv2["new"]=newp; mv2=mv2.merge(old.rename("old"),left_on="sample_id",right_index=True)
rn=rankdata(mv2["new"]); ro=rankdata(mv2["old"])
for w in (0.50,0.55,0.60,0.65):
    mv2[["sample_id"]].assign(membership_score=w*rn+(1-w)*ro).to_csv(f"/home/people/25275311/mia/sub_full_w{int(w*100)}.csv",index=False)
mv2[["sample_id"]].assign(membership_score=newp).to_csv("/home/people/25275311/mia/sub_full_pure.csv",index=False)
print("wrote sub_full_pure + sub_full_w50/55/60/65",flush=True)
