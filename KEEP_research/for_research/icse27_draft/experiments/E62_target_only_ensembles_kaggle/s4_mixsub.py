"""Kaggle submission files for the main solution (the 0.747 mix), from its saved validation scores.

The mix = per-language rank of each component, averaged (exactly the notebook's fusion step), over the five
helpers + the target-model classifier. Writes two files for all 5,000 validation rows:
  sub_main_honest.csv     the mix as the notebook produces it: no validation label is used anywhere
  sub_main_withlabels.csv the same mix, but the 2,500 revealed rows get their known label (1 / 0) instead:
                          what the leaderboard shows when revealed labels leak into a submission
and prints the honest score on the revealed rows (what 0.747 refers to).
Usage: python src/s4_mixsub.py <dir with *_val.npy> <validation.csv> <scores_attacks_full.csv> <out dir> [name] [comp,comp,...]
"""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve

D, VAL, ATT, OUT = sys.argv[1:5]
NAME = sys.argv[5] if len(sys.argv) > 5 else "main"                  # file-name tag
COMP = sys.argv[6].split(",") if len(sys.argv) > 6 else ["cl34_pre", "qw32_pre", "qw14_icse", "ds33_icse", "ds67_icse", "t_sc7b"]
v = pd.read_csv(VAL); L = v.membership.notna().values; y = (v.membership[L] == "member").values.astype(int)
lang = v.sample_id.str.split("-").str[0].values
R = pd.read_csv(ATT)[["neg_loss", "mink20", "mink20pp", "zlib"]].values[L]
K = sum((R[:, j] > np.quantile(R[y == 0, j], 0.99)) for j in range(4))


def ln(s):
    o = np.zeros(len(s))
    for k in np.unique(lang):
        m = lang == k; o[m] = rankdata(s[m]) / m.sum()
    return o


mix = sum(ln(np.load(f"{D}/{c}_val.npy").astype(float)) for c in COMP) / len(COMP)
a = roc_auc_score(y, mix[L]); thr = np.quantile(mix[L][y == 0], 0.99); h = (mix[L] > thr) & (y == 1)
n = ((1 - K / 4) * h).sum() / y.sum(); fp, tp, _ = roc_curve(y, mix[L])
print(f"honest, revealed rows: AUC {a:.4f}  TPR@1%FPR {tp[fp <= .01].max():.3f}  S {(a + n) / 2:.4f}")
pd.DataFrame({"sample_id": v.sample_id, "membership_score": mix}).to_csv(f"{OUT}/sub_{NAME}_honest.csv", index=False)
leak = mix.copy(); leak[L] = (v.membership[L] == "member").values.astype(float) * 2 - 0.5   # 1.5 / -0.5: outside [0,1]
pd.DataFrame({"sample_id": v.sample_id, "membership_score": leak}).to_csv(f"{OUT}/sub_{NAME}_withlabels.csv", index=False)
print("wrote", f"{OUT}/sub_{NAME}_honest.csv", f"{OUT}/sub_{NAME}_withlabels.csv")
