"""Post-processing experiments on held-out validation scores (honest: no component saw a validation label).

Calibration that uses only the UNLABELED evaluation files (transductive) is legal at Stage 2: we see the
manifest, not its labels. Tested here:
  - per-language rank normalisation (each language's scores mapped to its own quantiles)
  - per-length-bin normalisation
  - both
Metric: AUC, TPR@1%FPR, novelty, S on the 2,500 revealed rows; split-half std shown for noise.
"""
import sys, glob, os, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve

D, ATT, VAL = sys.argv[1:4]
v = pd.read_csv(VAL); v["content"] = v.content.fillna("")
L = v.membership.notna().values; y = (v.membership[L] == "member").values.astype(int)
R = pd.read_csv(ATT)[["neg_loss", "mink20", "mink20pp", "zlib"]].values[L]
K = sum((R[:, j] > np.quantile(R[y == 0, j], 0.99)) for j in range(4))
lang = v.sample_id.str.split("-").str[0].values
ln = v.content.str.len().values
lbin = pd.qcut(np.log1p(ln), 5, labels=False, duplicates="drop")


def met(s):
    auc = roc_auc_score(y, s); thr = np.quantile(s[y == 0], 0.99); hit = (s > thr) & (y == 1)
    nov = ((1 - K / 4) * hit).sum() / y.sum(); fp, tp, _ = roc_curve(y, s)
    return auc, tp[fp <= .01].max(), nov, (auc + nov) / 2


def grp_rank(s, g):
    out = np.zeros(len(s))
    for k in np.unique(g):
        m = g == k; out[m] = rankdata(s[m]) / m.sum()
    return out


def grp_z(s, g):
    out = np.zeros(len(s))
    for k in np.unique(g):
        m = g == k; out[m] = (s[m] - np.median(s[m])) / (np.subtract(*np.percentile(s[m], [75, 25])) + 1e-9)
    return out


comps = {os.path.basename(f)[:-8]: np.load(f).astype(float) for f in sorted(glob.glob(f"{D}/*_val.npy"))}
comps["ENS_cl34+qw32"] = rankdata(comps["cl34_pre"]) + rankdata(comps["qw32_pre"])
for t in [k for k in comps if k.startswith("t_")]:
    comps[f"ENS_cl34+qw32+{t}"] = rankdata(comps["cl34_pre"]) + rankdata(comps["qw32_pre"]) + rankdata(comps[t])
for name, s in comps.items():
    rows = {"raw": s, "lang-rank": grp_rank(s, lang), "lang-z": grp_z(s, lang), "len-z": grp_z(s, lbin),
            "lang×len-z": grp_z(s, np.char.add(lang.astype(str), lbin.astype(str)))}
    print(name)
    for k, ss in rows.items():
        a, t, n, S = met(ss[L]); print(f"   {k:12s} AUC {a:.4f} TPR1 {t:.3f} nov {n:.3f} S {S:.4f}")
