import numpy as np, pandas as pd, sys
sys.path.insert(0,"/home/people/25275311/mia/src")
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
X=np.load("/scratch/25275311/act_15b.npy").astype(np.float32)
meta=pd.read_csv("/scratch/25275311/act_15b_meta.csv")
lab_mask=meta["membership"].notna().values
y=(meta.loc[lab_mask,"membership"]=="member").astype(int).values
Xl=X[lab_mask]
print("features:",X.shape,"labeled:",Xl.shape)
cv=StratifiedKFold(5,shuffle=True,random_state=0)
best=None
for name,pipe in [("PCA128+LR", make_pipeline(StandardScaler(),PCA(128,random_state=0),LogisticRegression(max_iter=3000,C=1.0))),
                  ("PCA256+LR", make_pipeline(StandardScaler(),PCA(256,random_state=0),LogisticRegression(max_iter=3000,C=0.5))),
                  ("LR_L2strong", make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.005)))]:
    oof=cross_val_predict(pipe,Xl,y,cv=cv,method="predict_proba")[:,1]
    auc=roc_auc_score(y,oof); print("  %-12s OOF AUC=%.4f"%(name,auc))
    if best is None or auc>best[1]: best=(name,auc,pipe)
print("BEST probe:",best[0],round(best[1],4),"(cross-scale diff was 0.679)")
# fit best on all labeled, predict everything
best[2].fit(Xl,y); probe_all=best[2].predict_proba(X)[:,1]
meta["probe"]=probe_all
# blend with cross-scale
d3=pd.read_csv("/home/people/25275311/mia/scores_submit_all.csv")[["sample_id","neg_loss"]].rename(columns={"neg_loss":"nl3"})
d15=pd.read_csv("/home/people/25275311/mia/scores_submit_15b.csv")[["sample_id","neg_loss","mink20"]].rename(columns={"neg_loss":"nl15","mink20":"mk15"})
m=meta.merge(d3,on="sample_id").merge(d15,on="sample_id"); m["diff"]=m["nl15"]-m["nl3"]
def rk(x): return rankdata(np.nan_to_num(x,nan=np.nanmin(x)))
ml=m[m["membership"].notna()].copy(); yl=(ml["membership"]=="member").astype(int).values
def auc(col): return roc_auc_score(yl, m.loc[ml.index,col])
print("probe alone AUC (all-fit, in-sample, optimistic):", round(auc("probe"),4))
CANDS={"probe": m["probe"].values, "probe+diff": rk(m["probe"])+rk(m["diff"]),
       "probe+mk15+diff": rk(m["probe"])+rk(m["mk15"])+rk(m["diff"])}
for n,v in CANDS.items():
    m["_t"]=v; print("  blend %-16s AUC=%.4f"%(n, roc_auc_score(yl,m.loc[ml.index,"_t"])))
# write submissions for the OOF-validated probe blend
for n,v in CANDS.items():
    s=m[["sample_id"]].copy(); s["membership_score"]=np.asarray(v,float); s.to_csv(f"/home/people/25275311/mia/sub_probe_{n.replace('+','_')}.csv",index=False)
print("wrote probe submissions | trust the OOF AUC (%.4f) not in-sample"%best[1])
