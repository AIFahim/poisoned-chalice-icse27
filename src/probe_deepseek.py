"""Probe on DeepSeek-Coder-33B activations.

This is a REPLACEMENT-driver test, not another blend component. The bar is ft2's 0.8943 AUC /
0.3396 TPR@1%FPR: clear it and Qwen takes over as the AUC driver (which is how ft2 displaced the
frozen probe and took the LB 0.635 -> 0.684); miss it and we discard it. Adding models as extra
components has failed twice (Mellum score-blend r=0.81; 15b(+)Mellum feature fusion).

Handicap to keep in mind when reading the number: Qwen was not trained on The Stack, and
"member" here is defined by StarCoder2's training data. That cost Mellum-4B real ground
(0.8501 vs the 15b's 0.8698), so Qwen-32B has to overcome it from a stronger base.
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, glob
from sklearn.metrics import roc_auc_score, roc_curve
S="/scratch/25275311/"; H="/home/people/25275311/mia/"
dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
parts=sorted(glob.glob(S+"ds_train_*.npy"), key=lambda p:int(p.split("_")[-1].split(".")[0]))
assert len(parts)==2, parts
X=np.vstack([np.load(p) for p in parts]).astype(np.float32)
meta=pd.concat([pd.read_csv(p.replace(".npy","_meta.csv")) for p in parts],ignore_index=True)
ref=pd.read_csv(S+"act_trainfull_15b_meta.csv")
assert len(meta)==len(ref)==49040,(len(meta),len(ref))
assert (meta["sample_id"].values==ref["sample_id"].values).all(),"row order mismatch vs 15b features"
y=(meta["membership"]=="member").astype(np.float32).values
Xv=np.load(S+"ds_val.npy").astype(np.float32); mv=pd.read_csv(S+"ds_val_meta.csv")
lab=mv["membership"].notna().values; yv=(mv.loc[lab,"membership"]=="member").astype(np.float32).values
print("X",X.shape,"Xv",Xv.shape,flush=True)
# DeepSeek-33B in 4-bit emits NaN for ~0.5% of inputs -- exactly one layer block (7,168 dims)
# per affected row, on 27/5,000 val and 127/24,520 train rows. Values are otherwise in range
# (absmax 913), so this is fp16/nf4 instability in the model, not extraction overflow. Use
# NaN-aware statistics, then zero the residual NaNs (== the column mean after standardising),
# which imputes the affected layer rather than dropping the file.
n_bad_tr=int((~np.isfinite(X)).any(1).sum()); n_bad_v=int((~np.isfinite(Xv)).any(1).sum())
print("NaN rows: train %d/%d  val %d/%d (imputing the affected layer block)"%(n_bad_tr,len(X),n_bad_v,len(Xv)),flush=True)
mu=np.nanmean(X,0); sd=np.nanstd(X,0)+1e-6
X=np.nan_to_num((X-mu)/sd, nan=0.0, posinf=0.0, neginf=0.0)
Xv=np.nan_to_num((Xv-mu)/sd, nan=0.0, posinf=0.0, neginf=0.0)
idx=np.random.RandomState(0).permutation(len(X)); cut=int(0.9*len(X))
tri,vai=idx[:cut],np.sort(idx[cut:])
Xt=torch.tensor(X[tri]).to(dev); yt=torch.tensor(y[tri]).to(dev)
Xe=torch.tensor(X[vai]).to(dev); ye=y[vai]
Xvl=torch.tensor(Xv[lab]).to(dev); Xall=torch.tensor(Xv).to(dev); D=X.shape[1]
def tpr_at(t,s,yy):
    f,tp,_=roc_curve(yy,s); ok=f<=t
    return float(tp[ok].max()) if ok.any() else 0.0
torch.manual_seed(0)
net=nn.Sequential(nn.Linear(D,1024),nn.ReLU(),nn.Dropout(0.4),nn.Linear(1024,1)).to(dev)
opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4); lf=nn.BCEWithLogitsLoss()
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
    if ep%10==0: print("  ep %d holdout %.4f (best %.4f)"%(ep,a,best),flush=True)
    if pat>=15: break
net.load_state_dict(st); net.eval()
with torch.no_grad():
    pl=torch.sigmoid(net(Xvl).squeeze(1)).cpu().numpy(); pa=torch.sigmoid(net(Xall).squeeze(1)).cpu().numpy()
auc=roc_auc_score(yv,pl); t1=tpr_at(0.01,pl,yv)
print("RESULT_DS AUC=%.4f TPR@1%%=%.4f  | ft2 0.8943/0.3396, frozen15b 0.8698/0.3110, mellum4b 0.8501"
      %(auc,t1),flush=True)
print("VERDICT:", "BEATS ft2 -> candidate replacement driver" if auc>0.8943 else "does not beat ft2 -> discard",flush=True)
torch.save({"state":st,"mu":mu,"sd":sd,"D":D,"auc":auc,"tpr1":t1},S+"probe_deepseek.pt")
mv[["sample_id"]].assign(membership_score=pa).to_csv(H+"sub_deepseek_pure.csv",index=False)
print("DSPROBE_DONE",flush=True)
