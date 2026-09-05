import pandas as pd, numpy as np, sys
sys.path.insert(0,"/home/people/25275311/mia/src")
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
s3=pd.read_csv("/home/people/25275311/mia/sersem_3b.csv").rename(columns={"neg_loss":"nl3","ew":"ew3","ew2":"ew2_3","hi_ent_mink":"hi3"})
s15=pd.read_csv("/home/people/25275311/mia/sersem_15b.csv").rename(columns={"neg_loss":"nl15","ew":"ew15","ew2":"ew2_15","hi_ent_mink":"hi15"})
d15=pd.read_csv("/home/people/25275311/mia/scores_submit_15b.csv")[["sample_id","mink20"]].rename(columns={"mink20":"mk15"})
m=s3[["sample_id","membership","nl3","ew3","ew2_3","hi3"]].merge(s15[["sample_id","nl15","ew15","ew2_15","hi15"]],on="sample_id").merge(d15,on="sample_id")
def rk(x): return rankdata(np.nan_to_num(x,nan=np.nanmin(x)))
m["diff"]=m["nl15"]-m["nl3"]
m["ew_diff"]=m["ew15"]-m["ew3"]          # entropy-weighted cross-scale
m["ew2_diff"]=m["ew2_15"]-m["ew2_3"]
m["hi_diff"]=m["hi15"]-m["hi3"]
lab=m.dropna(subset=["membership"]).copy(); lab["label"]=(lab["membership"]=="member").astype(int)
y=lab["label"].values
def caught(s): thr=np.quantile(s[y==0],0.99); return (s>thr)&(y==1)
REF=["nl3","nl15","mk15"]; kc=np.zeros(len(lab))
for r in REF: kc+=caught(m.loc[lab.index,r].values).astype(int)
w=1-kc/len(REF); Wt=w[y==1].sum()
def sfin(v):
    s=np.asarray(v,float)[np.isin(m.index,lab.index)]
    a=roc_auc_score(y,s); nv=w[caught(s)].sum()/Wt; return a,nv,0.5*(a+nv)
print("=== single entropy-weighted features (AUC) ===")
for c in ["ew15","ew2_15","hi15","ew_diff","ew2_diff","hi_diff"]:
    print("  %-9s AUC=%.4f"%(c, sfin(m[c])[0]))
CANDS={
 "current#1 (mk15+diff)":  rk(m["mk15"])+rk(m["diff"]),
 "ew15+ew_diff":           rk(m["ew15"])+rk(m["ew_diff"]),
 "mk15+ew_diff":           rk(m["mk15"])+rk(m["ew_diff"]),
 "mk15+diff+ew_diff":      rk(m["mk15"])+rk(m["diff"])+rk(m["ew_diff"]),
 "ew15+diff":              rk(m["ew15"])+rk(m["diff"]),
 "all":                    rk(m["mk15"])+rk(m["diff"])+rk(m["ew_diff"])+rk(m["ew15"]),
}
print("%-24s %6s %8s %8s"%("cand","AUC","novelty","S_final")); best=None
for n,v in CANDS.items():
    a,nv,sf=sfin(v); print("%-24s %.4f %8.4f %8.4f"%(n,a,nv,sf))
    if best is None or sf>best[1]: best=(n,sf,v)
print("BEST:",best[0],round(best[1],4),"(beat ~0.363 to submit)")
if best[1]>0.3635:
    m["membership_score"]=np.asarray(best[2],float)
    m[["sample_id","membership_score"]].to_csv("/home/people/25275311/mia/sub_sersem_best.csv",index=False)
    print(">>> BEATS current #1 -> wrote sub_sersem_best.csv")
else: print(">>> no improvement")
