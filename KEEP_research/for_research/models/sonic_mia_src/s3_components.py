"""Exact honest scores of the main solution's components and mixes on the 2,500 revealed validation rows.
Usage: python src/s3_components.py <dir with *_val.npy> <validation.csv> <scores_attacks_full.csv>
"""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve
D, VAL, ATT = sys.argv[1:4]
v = pd.read_csv(VAL); L = v.membership.notna().values; y = (v.membership[L] == "member").values.astype(int)
lang = v.sample_id.str.split("-").str[0].values
R = pd.read_csv(ATT)[["neg_loss", "mink20", "mink20pp", "zlib"]].values[L]
K = sum((R[:, j] > np.quantile(R[y == 0, j], 0.99)) for j in range(4))


def ln(s):
    o = np.zeros(len(s))
    for k in np.unique(lang):
        m = lang == k; o[m] = rankdata(s[m]) / m.sum()
    return o


def met(s):
    a = roc_auc_score(y, s); thr = np.quantile(s[y == 0], 0.99); h = (s > thr) & (y == 1)
    n = ((1 - K / 4) * h).sum() / y.sum(); fp, tp, _ = roc_curve(y, s)
    return f"AUC {a:.4f}  TPR@1%FPR {tp[fp <= .01].max():.3f}  S {(a + n) / 2:.4f}"


C = {n: ln(np.load(f"{D}/{n}_val.npy").astype(float)) for n in ["cl34_pre", "qw32_pre", "qw14_icse", "ds33_icse", "ds67_icse", "t_sc7b"]}
for n, s in C.items():
    print(f"{n:12s} alone        {met(s[L])}")
H = ["cl34_pre", "qw32_pre", "qw14_icse", "ds33_icse", "ds67_icse"]
print(f"{'5 helpers, no target':25s} {met(sum(C[n] for n in H)[L])}")
print(f"{'5 helpers + target sc7b':25s} {met(sum(C.values())[L])}")
