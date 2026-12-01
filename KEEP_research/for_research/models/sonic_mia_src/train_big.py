"""Train the activation probe on train.csv activations (20k), test on validation-labeled, submit."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
# train features/labels
Xtr=np.load("/scratch/25275311/act_train_15b.npy").astype(np.float32)
mtr=pd.read_csv("/scratch/25275311/act_train_15b_meta.csv")
ytr=(mtr["membership"]=="member").astype(int).values
# validation features/labels (act_15b.npy from earlier)
Xv=np.load("/scratch/25275311/act_15b.npy").astype(np.float32)
mv=pd.read_csv("/scratch/25275311/act_15b_meta.csv")
lab=mv["membership"].notna().values; yv=(mv.loc[lab,"membership"]=="member").astype(int).values
print("train",Xtr.shape,"val-labeled",lab.sum(),flush=True)
sc=StandardScaler().fit(Xtr); Xtr_s=sc.transform(Xtr); Xv_s=sc.transform(Xv)
best=None
for name,clf in [("LR C=0.01",LogisticRegression(max_iter=3000,C=0.01)),
                 ("LR C=0.1",LogisticRegression(max_iter=3000,C=0.1)),
                 ("LR C=1.0",LogisticRegression(max_iter=3000,C=1.0)),
                 ("MLP(256)",MLPClassifier((256,),max_iter=120,early_stopping=True,random_state=0))]:
    clf.fit(Xtr_s,ytr)
    auc=roc_auc_score(yv, clf.predict_proba(Xv_s[lab])[:,1])
    print("  %-10s val-labeled AUC=%.4f"%(name,auc),flush=True)
    if best is None or auc>best[1]: best=(name,auc,clf)
print("BEST %s val AUC=%.4f (2500-row probe was 0.738 -> LB 0.517)"%(best[0],round(best[1],4)),flush=True)
if best[1]>0.742:
    pred=best[2].predict_proba(Xv_s)[:,1]
    out=mv[["sample_id"]].copy(); out["membership_score"]=pred
    out.to_csv("/home/people/25275311/mia/sub_bigprobe.csv",index=False)
    print(">>> more data helps -> wrote sub_bigprobe.csv (SUBMIT)",flush=True)
else: print(">>> no gain from more training data",flush=True)
