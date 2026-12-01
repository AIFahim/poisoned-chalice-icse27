import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
meta=pd.read_csv("/scratch/25275311/act_15b_meta.csv")
lab=meta["membership"].notna().values; y=(meta.loc[lab,"membership"]=="member").astype(int).values
cv=StratifiedKFold(5,shuffle=True,random_state=0)
def oof(path):
    X=np.load(path).astype(np.float32)
    p=make_pipeline(StandardScaler(),LogisticRegression(max_iter=4000,C=0.005))
    o=cross_val_predict(p,X[lab],y,cv=cv,method="predict_proba",n_jobs=3)[:,1]
    return o, roc_auc_score(y,o), X
o15,a15,X15=oof("/scratch/25275311/act_15b.npy"); print("15b probe OOF AUC=%.4f"%a15,flush=True)
o7,a7,X7=oof("/scratch/25275311/act_7b.npy");   print("7b  probe OOF AUC=%.4f"%a7,flush=True)
o3,a3,X3=oof("/scratch/25275311/act_3b.npy");   print("3b  probe OOF AUC=%.4f"%a3,flush=True)
from scipy.stats import rankdata
for name,ens in [("15+7",(rankdata(o15)+rankdata(o7))),("15+7+3",(rankdata(o15)+rankdata(o7)+rankdata(o3))),("15+7 wtd",(2*rankdata(o15)+rankdata(o7)))]:
    print("ensemble %-8s OOF AUC=%.4f"%(name, roc_auc_score(y,ens)),flush=True)
# best ensemble -> fit each on all labeled, predict all, rank-avg
best=max([("15+7",rankdata(o15)+rankdata(o7)),("15+7+3",rankdata(o15)+rankdata(o7)+rankdata(o3))],key=lambda kv: roc_auc_score(y,kv[1]))
print("BEST ensemble:",best[0],round(roc_auc_score(y,best[1]),4),"(single 15b=%.4f -> LB 0.517)"%a15,flush=True)
if roc_auc_score(y,best[1])>a15+0.004:
    def full(path):
        X=np.load(path).astype(np.float32)
        return make_pipeline(StandardScaler(),LogisticRegression(max_iter=4000,C=0.005)).fit(X[lab],y).predict_proba(X)[:,1]
    p15,p7,p3=full("/scratch/25275311/act_15b.npy"),full("/scratch/25275311/act_7b.npy"),full("/scratch/25275311/act_3b.npy")
    pred=rankdata(p15)+rankdata(p7)+(rankdata(p3) if "3" in best[0] else 0)
    out=meta[["sample_id"]].copy(); out["membership_score"]=pred
    out.to_csv("/home/people/25275311/mia/sub_probe_ensemble.csv",index=False)
    print(">>> ensemble beats single 15b -> wrote sub_probe_ensemble.csv (SUBMIT)",flush=True)
else: print(">>> ensemble no meaningful gain over single 15b probe",flush=True)
