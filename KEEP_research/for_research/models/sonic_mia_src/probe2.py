import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
X=np.load("/scratch/25275311/act2_15b.npy").astype(np.float32)
meta=pd.read_csv("/scratch/25275311/act2_15b_meta.csv")
lab=meta["membership"].notna().values; y=(meta.loc[lab,"membership"]=="member").astype(int).values
print("features",X.shape,flush=True)
cv=StratifiedKFold(5,shuffle=True,random_state=0)
cfgs={"LR_L2 C=0.005":make_pipeline(StandardScaler(),LogisticRegression(max_iter=4000,C=0.005)),
      "LR_L2 C=0.002":make_pipeline(StandardScaler(),LogisticRegression(max_iter=4000,C=0.002)),
      "PCA256+LR":make_pipeline(StandardScaler(),PCA(256,random_state=0),LogisticRegression(max_iter=4000,C=0.5))}
best=None
for n,p in cfgs.items():
    oof=cross_val_predict(p,X[lab],y,cv=cv,method="predict_proba",n_jobs=3)[:,1]
    a=roc_auc_score(y,oof); print("  %-14s OOF AUC=%.4f"%(n,a),flush=True)
    if best is None or a>best[1]: best=(n,a,p)
print("BEST %s OOF=%.4f (prev probe 0.738 -> LB 0.517)"%(best[0],round(best[1],4)),flush=True)
if best[1]>0.742:
    best[2].fit(X[lab],y); pred=best[2].predict_proba(X)[:,1]
    out=meta[["sample_id"]].copy(); out["membership_score"]=pred
    out.to_csv("/home/people/25275311/mia/sub_probe2.csv",index=False)
    print(">>> improved -> wrote sub_probe2.csv (SUBMIT)",flush=True)
else: print(">>> no improvement over 0.738",flush=True)
