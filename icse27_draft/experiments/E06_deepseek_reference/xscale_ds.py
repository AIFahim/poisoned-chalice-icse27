import pandas as pd, numpy as np, sys
sys.path.insert(0,"/home/people/25275311/mia/src")
from metric import evaluate
from scipy.stats import rankdata
d3=pd.read_csv("/home/people/25275311/mia/scores_submit_all.csv")
d15=pd.read_csv("/home/people/25275311/mia/scores_submit_15b.csv")
ds=pd.read_csv("/home/people/25275311/mia/scores_submit_deepseek.csv")
m=d3[["sample_id","membership","neg_loss","mink20"]].rename(columns={"neg_loss":"nl3","mink20":"mk3"})
m=m.merge(d15[["sample_id","neg_loss","mink20"]].rename(columns={"neg_loss":"nl15","mink20":"mk15"}),on="sample_id")
m=m.merge(ds[["sample_id","neg_loss","mink20"]].rename(columns={"neg_loss":"nlds","mink20":"mkds"}),on="sample_id")
def rk(x): return rankdata(np.nan_to_num(x,nan=np.nanmin(x)))
m["d15_3"]=m["nl15"]-m["nl3"]
m["r15_ds"]=m["nl15"]-m["nlds"]     # starcoder2-15b knows it, deepseek doesn't -> Stack member
m["r3_ds"] =m["nl3"]-m["nlds"]
m["rmk_ds"]=m["mk15"]-m["mkds"]
lab=m.dropna(subset=["membership"]).copy(); lab["label"]=(lab["membership"]=="member").astype(int)
def a(col): return evaluate(lab["label"], m.loc[lab.index,col])["auc"]
print("=== single-feature CV AUC ===")
for c in ["nl15","mk15","d15_3","nlds","r15_ds","r3_ds","rmk_ds"]:
    print("  %-7s %.4f"%(c,a(c)))
cands={
 "current_best (mk15+d15_3)": rk(m["mk15"])+rk(m["d15_3"]),
 "+ds_ratio":                 rk(m["mk15"])+rk(m["d15_3"])+rk(m["r15_ds"]),
 "mk15+ds_ratio":             rk(m["mk15"])+rk(m["r15_ds"]),
 "d15_3+ds_ratio":            rk(m["d15_3"])+rk(m["r15_ds"]),
 "all3":                      rk(m["mk15"])+rk(m["d15_3"])+rk(m["r15_ds"])+rk(m["rmk_ds"]),
}
print("=== blend CV AUC (beat 0.6794) ===")
best=None
for n,v in cands.items():
    m["_t"]=v; auc=evaluate(lab["label"],m.loc[lab.index,"_t"])["auc"]
    print("  %-26s %.4f"%(n,auc))
    if best is None or auc>best[1]: best=(n,auc,v.copy())
print("BEST:",best[0],round(best[1],4))
m["membership_score"]=best[2]
m[["sample_id","membership_score"]].to_csv("/home/people/25275311/mia/sub_ds_best.csv",index=False)
print("wrote sub_ds_best.csv")
