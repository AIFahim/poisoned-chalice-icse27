import pandas as pd, numpy as np, sys
sys.path.insert(0,"/home/people/25275311/mia/src")
from metric import evaluate
from scipy.stats import rankdata
d3=pd.read_csv("/home/people/25275311/mia/scores_submit_3b_1024.csv")
d15=pd.read_csv("/home/people/25275311/mia/scores_submit_15b_1024.csv")
m=d3[["sample_id","membership","neg_loss","mink20"]].rename(columns={"neg_loss":"nl3","mink20":"mk3"})
m=m.merge(d15[["sample_id","neg_loss","mink20","mink20pp"]].rename(columns={"neg_loss":"nl15","mink20":"mk15","mink20pp":"pp15"}),on="sample_id")
def rk(x): return rankdata(np.nan_to_num(x,nan=np.nanmin(x)))
m["diff"]=m["nl15"]-m["nl3"]
m["blend"]=rk(m["mk15"])+rk(m["diff"])   # the winning recipe, at 1024
lab=m.dropna(subset=["membership"]).copy(); lab["label"]=(lab["membership"]=="member").astype(int)
print("=== CV @1024 (beat 0.6794 to help) ===")
for c in ["nl15","mk15","diff","blend"]:
    e=evaluate(lab["label"], m.loc[lab.index,c]); print("  %-6s auc=%.4f tpr@1%%=%.4f"%(c,e["auc"],e["tpr@1%fpr"]))
m["membership_score"]=m["blend"]
m[["sample_id","membership_score"]].to_csv("/home/people/25275311/mia/sub_1024_blend.csv",index=False)
print("wrote sub_1024_blend.csv")
