import pandas as pd, numpy as np, sys
sys.path.insert(0,"/home/people/25275311/mia/src")
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
d3=pd.read_csv("/home/people/25275311/mia/scores_submit_all.csv").rename(columns={"neg_loss":"nl3"})
d15=pd.read_csv("/home/people/25275311/mia/scores_submit_15b.csv").rename(columns={"neg_loss":"nl15","mink20":"mk15"})
ex=pd.read_csv("/home/people/25275311/mia/scores_extract_15b.csv")
m=d3[["sample_id","membership","nl3"]].merge(d15[["sample_id","nl15","mk15"]],on="sample_id").merge(ex[["sample_id","extract_em","extract_lcp"]],on="sample_id")
def rk(x): return rankdata(np.nan_to_num(x,nan=np.nanmin(x)))
for c in ["extract_em","extract_lcp"]:
    m[c]=m[c].fillna(m[c].min())
m["diff"]=m["nl15"]-m["nl3"]
lab=m.dropna(subset=["membership"]).copy(); lab["label"]=(lab["membership"]=="member").astype(int)
y=lab["label"].values
def caught(s): thr=np.quantile(s[y==0],0.99); return (s>thr)&(y==1)
REF=["nl3","nl15","mk15"]; kc=np.zeros(len(lab))
for r in REF: kc+=caught(m.loc[lab.index,r].values).astype(int)
w=1-kc/len(REF); Wt=w[y==1].sum()
def sfin(v):
    s=np.asarray(v,float)[np.isin(m.index,lab.index)]
    a=roc_auc_score(y,s); nv=w[caught(s)].sum()/Wt; return a,nv,0.5*(a+nv)
print("extract_em single:", [round(x,4) for x in sfin(m["extract_em"])])
print("extract_lcp single:", [round(x,4) for x in sfin(m["extract_lcp"])])
CANDS={
 "current#1":            rk(m["mk15"])+rk(m["diff"]),
 "+extract_em":          rk(m["mk15"])+rk(m["diff"])+rk(m["extract_em"]),
 "+extract_lcp":         rk(m["mk15"])+rk(m["diff"])+rk(m["extract_lcp"]),
 "mk15+diff+em+lcp":     rk(m["mk15"])+rk(m["diff"])+rk(m["extract_em"])+rk(m["extract_lcp"]),
}
print("%-20s %6s %8s %8s"%("cand","AUC","novelty","S_final")); best=None
for n,v in CANDS.items():
    a,nv,sf=sfin(v); print("%-20s %.4f %8.4f %8.4f"%(n,a,nv,sf))
    if best is None or sf>best[1]: best=(n,sf,v)
print("BEST:",best[0],round(best[1],4),"(beat 0.3632 to submit)")
if best[1]>0.3634:
    m["membership_score"]=np.asarray(best[2],float)
    m[["sample_id","membership_score"]].to_csv("/home/people/25275311/mia/sub_extract_best.csv",index=False)
    print(">>> BEATS current -> wrote sub_extract_best.csv")
else: print(">>> no improvement over current #1")
