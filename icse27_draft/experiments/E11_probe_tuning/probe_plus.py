import numpy as np, pandas as pd, sys
sys.path.insert(0,"/home/people/25275311/mia/src")
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
X=np.load("/scratch/25275311/act_15b.npy").astype(np.float32)
meta=pd.read_csv("/scratch/25275311/act_15b_meta.csv")
# scalar features to concatenate
s15=pd.read_csv("/home/people/25275311/mia/sersem_15b.csv").rename(columns={"neg_loss":"nl15","ew":"ew15","hi_ent_mink":"hi15"})
s3=pd.read_csv("/home/people/25275311/mia/sersem_3b.csv").rename(columns={"neg_loss":"nl3","ew":"ew3"})
mk=pd.read_csv("/home/people/25275311/mia/scores_submit_15b.csv")[["sample_id","mink20","mink20pp"]]
sc=meta.merge(s15[["sample_id","nl15","ew15","hi15"]],on="sample_id").merge(s3[["sample_id","nl3","ew3"]],on="sample_id").merge(mk,on="sample_id")
sc["diff"]=sc["nl15"]-sc["nl3"]; sc["ewdiff"]=sc["ew15"]-sc["ew3"]
SCOLS=["nl15","ew15","hi15","nl3","ew3","mink20","mink20pp","diff","ewdiff"]
S=sc[SCOLS].fillna(sc[SCOLS].min()).values.astype(np.float32)
Xp=np.hstack([X,S])
lab=meta["membership"].notna().values; y=(meta.loc[lab,"membership"]=="member").astype(int).values
cv=StratifiedKFold(5,shuffle=True,random_state=0)
def oof(Xin):
    p=make_pipeline(StandardScaler(),LogisticRegression(max_iter=4000,C=0.005))
    return cross_val_predict(p,Xin[lab],y,cv=cv,method="predict_proba")[:,1]
o_act=oof(X); o_plus=oof(Xp)
print("probe (act only)   OOF AUC=%.4f"%roc_auc_score(y,o_act))
print("probe (act+scalars) OOF AUC=%.4f"%roc_auc_score(y,o_plus))
# ensemble of C values on act+scalars
os=[]
for C in [0.002,0.005,0.01,0.02]:
    p=make_pipeline(StandardScaler(),LogisticRegression(max_iter=4000,C=C))
    os.append(cross_val_predict(p,Xp[lab],y,cv=cv,method="predict_proba")[:,1])
o_ens=np.mean(os,0); print("probe ensemble (act+scalars) OOF AUC=%.4f"%roc_auc_score(y,o_ens))
best_auc=max(roc_auc_score(y,o_plus), roc_auc_score(y,o_ens)); use=o_plus if roc_auc_score(y,o_plus)>=roc_auc_score(y,o_ens) else o_ens
print("BEST OOF AUC=%.4f (prev submitted probe = 0.738 -> LB 0.517)"%best_auc)
if best_auc>0.742:
    # fit final on all labeled, predict all
    from sklearn.base import clone
    final=make_pipeline(StandardScaler(),LogisticRegression(max_iter=4000,C=0.005)).fit(Xp[lab],y)
    pred=final.predict_proba(Xp)[:,1]
    out=meta[["sample_id"]].copy(); out["membership_score"]=pred
    out.to_csv("/home/people/25275311/mia/sub_probe_plus.csv",index=False)
    print(">>> improved probe -> wrote sub_probe_plus.csv (SUBMIT)")
else: print(">>> no meaningful improvement over 0.738 probe")
