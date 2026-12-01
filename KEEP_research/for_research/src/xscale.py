import pandas as pd, numpy as np, sys
sys.path.insert(0,"/home/people/25275311/mia/src")
from metric import evaluate
from scipy.stats import rankdata
a=pd.read_csv("/home/people/25275311/mia/scores_submit_all.csv")
b=pd.read_csv("/home/people/25275311/mia/scores_submit_15b.csv")
m=a[["sample_id","membership","neg_loss","mink20","mink20pp"]].merge(
  b[["sample_id","neg_loss","mink20","mink20pp"]], on="sample_id", suffixes=("_3b","_15b"))
def rk(x): return rankdata(np.nan_to_num(x,nan=np.nanmin(x)))
m["diff_negloss"]=m["neg_loss_15b"]-m["neg_loss_3b"]
m["diff_mink"]=m["mink20_15b"]-m["mink20_3b"]
m["blend15_diff"]=rk(m["mink20_15b"])+rk(m["diff_negloss"])
m["blend_all"]=rk(m["neg_loss_15b"])+rk(m["mink20_15b"])+rk(m["diff_negloss"])
lab=m.dropna(subset=["membership"]).copy(); lab["label"]=(lab["membership"]=="member").astype(int)
print("labeled", len(lab))
for c in ["neg_loss_15b","mink20_15b","diff_negloss","diff_mink","blend15_diff","blend_all"]:
    e=evaluate(lab["label"], lab[c])
    print("  %-14s auc=%.4f tpr@5%%=%.4f tpr@1%%=%.4f" % (c, e["auc"], e["tpr@5%fpr"], e["tpr@1%fpr"]))
for col,fn in [("blend_all","sub_xscale_blendall.csv"),("blend15_diff","sub_xscale_blend.csv"),("diff_negloss","sub_xscale_diff.csv")]:
    s=m[["sample_id"]].copy(); s["membership_score"]=m[col].values
    s.to_csv("/home/people/25275311/mia/"+fn, index=False)
print("wrote xscale submissions")
