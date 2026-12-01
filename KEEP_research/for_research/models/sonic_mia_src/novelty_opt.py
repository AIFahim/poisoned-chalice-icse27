import pandas as pd, numpy as np, sys
sys.path.insert(0,"/home/people/25275311/mia/src")
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import rankdata
d3=pd.read_csv("/home/people/25275311/mia/scores_submit_all.csv").rename(columns={"neg_loss":"nl3","mink20":"mk3","mink20pp":"pp3"})
d7=pd.read_csv("/home/people/25275311/mia/scores_submit_7b.csv").rename(columns={"neg_loss":"nl7","mink20":"mk7"})
d15=pd.read_csv("/home/people/25275311/mia/scores_submit_15b.csv").rename(columns={"neg_loss":"nl15","mink20":"mk15","mink20pp":"pp15"})
m=d3[["sample_id","membership","nl3","mk3","pp3"]].merge(d7[["sample_id","nl7","mk7"]],on="sample_id").merge(d15[["sample_id","nl15","mk15","pp15"]],on="sample_id")
def rk(x): return rankdata(np.nan_to_num(x,nan=np.nanmin(x)))
m["diff"]=m["nl15"]-m["nl3"]; m["diff7"]=m["nl15"]-m["nl7"]
lab=m.dropna(subset=["membership"]).copy(); lab["label"]=(lab["membership"]=="member").astype(int)
y=lab["label"].values; idx=lab.index

def caught_at_1pct(scores, y):
    # threshold at 1% FPR (on negatives); return boolean mask of members caught
    thr=np.quantile(scores[y==0], 0.99)
    return (scores>thr)&(y==1)

# proxy reference attacks (standard single-model): loss & min-k at each scale
REF=["nl3","mk3","pp3","nl7","mk7","nl15","mk15"]
kc=np.zeros(len(lab))  # k_i per sample (only meaningful for members)
for r in REF:
    kc += caught_at_1pct(lab[r].values, y).astype(int)
N=len(REF)
w = 1 - kc/N                      # novelty weight per row (members)
memb = y==1
W_total = w[memb].sum()

def novelty(scores):
    c = caught_at_1pct(scores, y)
    return w[c].sum()/W_total

CANDS={
 "blend15_diff(current#1)": rk(m["mk15"])+rk(m["diff"]),
 "blend_all":               rk(m["nl15"])+rk(m["mk15"])+rk(m["diff"]),
 "pure_diff":               m["diff"].values,
 "mk15":                    m["mk15"].values,
 "diff_heavy":              rk(m["mk15"])+2*rk(m["diff"]),
 "diff_heavy3":             rk(m["mk15"])+3*rk(m["diff"]),
 "nl15+diff":               rk(m["nl15"])+rk(m["diff"]),
 "mk15+diff+pp15":          rk(m["mk15"])+rk(m["diff"])+rk(m["pp15"]),
}
print("%-24s %6s %8s %8s"%("candidate","AUC","novelty","S_final"))
best=None
for n,v in CANDS.items():
    v=np.asarray(v,float); sc=v[idx.values-idx.values.min()] if False else v[np.searchsorted(m.index,idx)]
    sc=v[np.isin(m.index,idx)]  # scores on labeled rows, aligned
    auc=roc_auc_score(y,sc); nov=novelty(sc); sf=0.5*(auc+nov)
    print("%-24s %.4f %8.4f %8.4f"%(n,auc,nov,sf))
    if best is None or sf>best[1]: best=(n,sf,v)
print("BEST:",best[0],round(best[1],4))
m["membership_score"]=best[2]
m[["sample_id","membership_score"]].to_csv("/home/people/25275311/mia/sub_novelty_best.csv",index=False)
# also save the diff_heavy variants for A/B
for n,col in [("blend15_diff",rk(m["mk15"])+rk(m["diff"])),("diff_heavy",rk(m["mk15"])+2*rk(m["diff"])),("pure_diff",m["diff"].values)]:
    s=m[["sample_id"]].copy(); s["membership_score"]=np.asarray(col,float); s.to_csv(f"/home/people/25275311/mia/sub_{n}.csv",index=False)
print("wrote submissions")
