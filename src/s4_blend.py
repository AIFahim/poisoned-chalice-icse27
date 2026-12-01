"""Rank-blend score files (all from ONE target model) and report honest metrics on the revealed rows.
Each argument: path[:weight] to a .npy (5,000 validation rows) or submission .csv. Per-language rank first.
Usage: python src/s4_blend.py <validation.csv> <scores_attacks_full.csv> a.npy:0.7 b.csv:0.3 ...
"""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve
v = pd.read_csv(sys.argv[1]); L = v.membership.notna().values; y = (v.membership[L] == "member").values.astype(int)
lang = v.sample_id.str.split("-").str[0].values
R = pd.read_csv(sys.argv[2])[["neg_loss", "mink20", "mink20pp", "zlib"]].values[L]
K = sum((R[:, j] > np.quantile(R[y == 0, j], 0.99)) for j in range(4))


def load(p):
    if p.endswith(".csv"):
        return pd.read_csv(p).set_index("sample_id").membership_score.reindex(v.sample_id).values.astype(float)
    return np.load(p).astype(float)


def ln(s):
    o = np.zeros(len(s))
    for k in np.unique(lang):
        m = lang == k; o[m] = rankdata(s[m]) / m.sum()
    return o


def met(s):
    a = roc_auc_score(y, s); thr = np.quantile(s[y == 0], 0.99); h = (s > thr) & (y == 1)
    n = ((1 - K / 4) * h).sum() / y.sum(); fp, tp, _ = roc_curve(y, s)
    return f"AUC {a:.4f}  TPR@1%FPR {tp[fp <= .01].max():.3f}  S {(a + n) / 2:.4f}"


parts = [(a.rsplit(":", 1)[0], float(a.rsplit(":", 1)[1]) if ":" in a.split("/")[-1] else 1.0) for a in sys.argv[3:]]
print(" + ".join(f"{w}*{p.split('/')[-1]}" for p, w in parts), "->", met(sum(w * ln(load(p)) for p, w in parts)[L]))
