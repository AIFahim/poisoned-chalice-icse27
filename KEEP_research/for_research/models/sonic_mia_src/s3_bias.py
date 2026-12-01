"""Score a Stage-2 submission on the 2,500 revealed validation rows, overall and with the data shortcuts removed.

The shortcut scores come from s2x_bias.py (bias_scores.npy: surface-feature GBM, char n-gram LR, nearest
train neighbour similarity and label; all model-free, fitted on train.csv only). "Without bias" = rows the
shortcuts cannot separate, and AUC computed inside bins of the combined shortcut score.
Usage: python src/s3_bias.py <submission.csv> <validation.csv> <scores_attacks_full.csv> <bias_scores.npy>
"""
import re, sys, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve

sub, VAL, ATT, BIAS = sys.argv[1:5]
v = pd.read_csv(VAL); L = v.membership.notna().values; y = (v.membership[L] == "member").values.astype(int)
s = pd.read_csv(sub).set_index("sample_id").membership_score.reindex(v.sample_id).values
assert np.isfinite(s).all(), "submission misses validation rows"
s = s[L]
R = pd.read_csv(ATT)[["neg_loss", "mink20", "mink20pp", "zlib"]].values[L]
K = sum((R[:, j] > np.quantile(R[y == 0, j], 0.99)) for j in range(4))
B = np.load(BIAS)[L]; s_surf, s_ng, nn_sim = B[:, 0], B[:, 1], B[:, 2]
has_yr = v.content.fillna("").str[:3000].str.contains(r"\b(?:19[89]\d|20[0-2]\d)\b").values[L]


def met(sc, yy, kk):
    a = roc_auc_score(yy, sc); thr = np.quantile(sc[yy == 0], 0.99); h = (sc > thr) & (yy == 1)
    n = ((1 - kk / 4) * h).sum() / yy.sum(); fp, tp, _ = roc_curve(yy, sc)
    return f"AUC {a:.4f}  TPR@1%FPR {tp[fp <= .01].max():.3f}  S {(a + n) / 2:.4f}  (n={len(yy)})"


print("all 2,500 revealed rows      ", met(s, y, K))
short = rankdata(s_surf) + rankdata(s_ng)
for name, m in [("no year mentioned", ~has_yr), ("nearest-train sim < 0.5", nn_sim < 0.5),
                ("nearest-train sim < 0.3", nn_sim < 0.3),
                ("shortcut-ambiguous mid 50%", (short > np.quantile(short, .25)) & (short < np.quantile(short, .75)))]:
    if m.sum() > 100 and 0 < y[m].mean() < 1:
        print(f"{name:29s}", met(s[m], y[m], K[m]))
bins = pd.qcut(short, 10, labels=False); aucs, w = [], []
for b in range(10):
    m = bins == b
    if 0 < y[m].mean() < 1:
        aucs.append(roc_auc_score(y[m], s[m])); w.append(m.sum())
print(f"AUC within shortcut deciles (bias removed): {np.average(aucs, weights=w):.4f}")
print(f"shortcut alone (no model) AUC: surface {roc_auc_score(y, s_surf):.4f}  char-ngram {roc_auc_score(y, s_ng):.4f}")
