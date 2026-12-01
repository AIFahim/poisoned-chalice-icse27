"""Combine target attacks + reference scores: ratio attack + blends. Reports CV metrics."""
import sys, pandas as pd, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric import evaluate
from scipy.stats import rankdata
A = pd.read_csv(sys.argv[1] if len(sys.argv)>1 else "scores_attacks_full.csv")
R = pd.read_csv(sys.argv[2] if len(sys.argv)>2 else "scores_ref_full.csv")
assert len(A)==len(R), (len(A),len(R))
# both iterate langs in same order, no shuffle -> aligned; sanity-check labels
assert (A["label"].values==R["label"].values).mean()>0.99, "alignment mismatch"
A["ref_neg_loss"]=R["ref_neg_loss"].values
A["ratio"]=A["neg_loss"]-A["ref_neg_loss"]      # target memorized more than ref => member
def rank(x): return rankdata(np.nan_to_num(x, nan=np.nanmin(x)))
A["blend_pp_ratio"]=rank(A["mink20pp"])+rank(A["ratio"])
A["blend_all"]=rank(A["mink20pp"])+rank(A["ratio"])+rank(A["mink20"])
print("=== POOLED CV (higher AUC / TPR better) ===")
for c in ["neg_loss","mink20","mink20pp","zlib","ref_neg_loss","ratio","blend_pp_ratio","blend_all"]:
    e=evaluate(A["label"], A[c]); print(f"  {c:15s} auc={e['auc']:.4f}  tpr@5%={e['tpr@5%fpr']:.4f}  tpr@1%={e['tpr@1%fpr']:.4f}")
print("\n=== per-language AUC ===")
for lang,g in A.groupby("lang"):
    print(f"  {lang:7s}", {c: round(evaluate(g['label'],g[c])['auc'],3) for c in ['neg_loss','mink20pp','ratio','blend_pp_ratio']})
