import pandas as pd, numpy as np, sys
sys.path.insert(0,"/home/people/25275311/mia/src")
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
d3=pd.read_csv("/home/people/25275311/mia/scores_submit_all.csv").rename(columns={"neg_loss":"nl3","mink20":"mk3","mink20pp":"pp3"})
d7=pd.read_csv("/home/people/25275311/mia/scores_submit_7b.csv").rename(columns={"neg_loss":"nl7","mink20":"mk7"})
d15=pd.read_csv("/home/people/25275311/mia/scores_submit_15b.csv").rename(columns={"neg_loss":"nl15","mink20":"mk15","mink20pp":"pp15"})
m=d3[["sample_id","membership","nl3","mk3","pp3"]].merge(d7[["sample_id","nl7","mk7"]],on="sample_id").merge(d15[["sample_id","nl15","mk15","pp15"]],on="sample_id")
def rk(x): return rankdata(np.nan_to_num(x,nan=np.nanmin(x)))
# loss = -neg_loss (positive). member -> low loss.
L3=-m["nl3"]; L15=-m["nl15"]
m["diff"]=m["nl15"]-m["nl3"]                    # 15b lower loss than 3b -> member
m["ratio"]=-(L15/(L3+1e-6))                     # loss15/loss3 low -> member (negate)
m["normdiff"]=(L3-L15)/(L3+1e-6)               # relative improvement 15b over 3b
lab=m.dropna(subset=["membership"]).copy(); lab["label"]=(lab["membership"]=="member").astype(int)
y=lab["label"].values; msk=np.isin(m.index,lab.index)
# novelty proxy (reference = standard single-model attacks)
def caught(s): 
    thr=np.quantile(s[y==0],0.99); return (s>thr)&(y==1)
REF=["nl3","mk3","pp3","nl7","mk7","nl15","mk15"]
kc=np.zeros(len(lab))
for r in REF: kc+=caught(m.loc[lab.index,r].values).astype(int)
w=1-kc/len(REF); Wt=w[y==1].sum()
def nov(s): return w[caught(s)].sum()/Wt
def sfin(col):
    s=m.loc[lab.index,col].values if isinstance(col,str) else col[msk]
    a=roc_auc_score(y,s); return a,nov(s),0.5*(a+nov(s))
CANDS={
 "current#1 (mk15+diff)": rk(m["mk15"])+rk(m["diff"]),
 "mk15+ratio":            rk(m["mk15"])+rk(m["ratio"]),
 "mk15+normdiff":         rk(m["mk15"])+rk(m["normdiff"]),
 "mk15+diff+normdiff":    rk(m["mk15"])+rk(m["diff"])+rk(m["normdiff"]),
 "pp15+diff":             rk(m["pp15"])+rk(m["diff"]),
 "mk15+diff+pp15+normdiff":rk(m["mk15"])+rk(m["diff"])+rk(m["pp15"])+rk(m["normdiff"]),
}
print("%-26s %6s %8s %8s"%("candidate","AUC","novelty","S_final"))
best=None
for n,v in CANDS.items():
    a,nv,sf=sfin(np.asarray(v,float)); print("%-26s %.4f %8.4f %8.4f"%(n,a,nv,sf))
    if best is None or sf>best[1]: best=(n,sf,v)
print("BEST:",best[0],round(best[1],4),"| current#1 proxy = 0.3631, actual LB = 0.36322")
if best[1]>0.3632:
    m["membership_score"]=np.asarray(best[2],float)
    m[["sample_id","membership_score"]].to_csv("/home/people/25275311/mia/sub_tweak_best.csv",index=False)
    print(">>> BEATS current -> wrote sub_tweak_best.csv (SUBMIT)")
else:
    print(">>> no tweak beats current #1; nothing to submit")
