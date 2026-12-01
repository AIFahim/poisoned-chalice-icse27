import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
for m in ["starcoder2-3b","Mellum-4b-base"]:
    p="/scratch/25275311/s2r/smoke_"+m+"_smoke"
    try: meta=pd.read_csv(p+"_meta.csv")
    except Exception as e: print(m,e); continue
    lab=meta.membership.notna().values; y=(meta.membership=="member").values[lab]
    sc=np.load(p+"_scalars.npy")
    print(m, "scalars nan",np.isnan(sc).sum(), "row0",np.round(sc[0],3))
    for j,n in enumerate(["nll","nll_head","mink20","minkpp20","zlib","ent","top1","nll_std","ntok"]):
        print("  ",n, round(roc_auc_score(y,-sc[lab,j]),3))
    for q in ["head","mean","mink"]:
        X=np.load(p+"_"+q+".npy").astype(np.float32); print("  ",q,X.shape,"zero rows",(np.abs(X).sum(1)==0).sum(),"absmean",np.abs(X).mean().round(3))
