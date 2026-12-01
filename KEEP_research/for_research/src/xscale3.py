import pandas as pd, numpy as np, sys, itertools
sys.path.insert(0,"/home/people/25275311/mia/src")
from metric import evaluate
from scipy.stats import rankdata
d3=pd.read_csv("/home/people/25275311/mia/scores_submit_all.csv")
d7=pd.read_csv("/home/people/25275311/mia/scores_submit_7b.csv")
d15=pd.read_csv("/home/people/25275311/mia/scores_submit_15b.csv")
m=d3[["sample_id","membership","neg_loss","mink20","mink20pp"]].rename(columns={"neg_loss":"nl_3","mink20":"mk_3","mink20pp":"pp_3"})
m=m.merge(d7[["sample_id","neg_loss","mink20"]].rename(columns={"neg_loss":"nl_7","mink20":"mk_7"}),on="sample_id")
m=m.merge(d15[["sample_id","neg_loss","mink20"]].rename(columns={"neg_loss":"nl_15","mink20":"mk_15"}),on="sample_id")
def rk(x): return rankdata(np.nan_to_num(x,nan=np.nanmin(x)))
# cross-scale diffs
m["d_15_3"]=m["nl_15"]-m["nl_3"]; m["d_15_7"]=m["nl_15"]-m["nl_7"]; m["d_7_3"]=m["nl_7"]-m["nl_3"]
m["dmk_15_3"]=m["mk_15"]-m["mk_3"]; m["dmk_15_7"]=m["mk_15"]-m["mk_7"]
lab=m.dropna(subset=["membership"]).copy(); lab["label"]=(lab["membership"]=="member").astype(int)
def auc(col): return evaluate(lab["label"],m.loc[lab.index,col])["auc"]
# candidate blends (rank sums)
cands={
 "prev_best (mk15+d15_3)": rk(m["mk_15"])+rk(m["d_15_3"]),
 "3scale_A": rk(m["mk_15"])+rk(m["d_15_3"])+rk(m["d_7_3"]),
 "3scale_B": rk(m["mk_15"])+rk(m["mk_7"])+rk(m["d_15_3"])+rk(m["d_7_3"]),
 "3scale_C": rk(m["nl_15"])+rk(m["mk_15"])+rk(m["d_15_7"])+rk(m["d_7_3"]),
 "3scale_D": rk(m["mk_15"])+rk(m["d_15_3"])+rk(m["dmk_15_7"]),
 "allfeat": sum(rk(m[c]) for c in ["nl_15","mk_15","mk_7","d_15_3","d_15_7","d_7_3"]),
}
best=None
for name,v in cands.items():
    m["_t"]=v; a=evaluate(lab["label"],m.loc[lab.index,"_t"])["auc"]
    print("  %-24s CV_AUC=%.4f"%(name,a))
    if best is None or a>best[1]: best=(name,a,v.copy())
print("BEST:",best[0],round(best[1],4))
m["membership_score"]=best[2]
m[["sample_id","membership_score"]].to_csv("/home/people/25275311/mia/sub_3scale_best.csv",index=False)
print("wrote sub_3scale_best.csv")
