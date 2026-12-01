"""Honest blend analysis of held-out validation scores (no component was trained on any validation row).

usage: s2x_blend.py <dir with *_val.npy> <attacks csv> <validation.csv> [--write name=comp:w,comp:w ...]
Prints AUC / TPR@1% / novelty / S for every component and for blends. Blend weights are chosen on one half
of the 2,500 revealed rows and tested on the other half (2-fold, both directions), so the printed CV number
is not tuned on the rows it reports.
"""
import sys, glob, os, itertools, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve

D, ATT, VAL = sys.argv[1:4]
v = pd.read_csv(VAL); L = v.membership.notna().values
y = (v.membership[L] == "member").values.astype(int)
R = pd.read_csv(ATT)[["neg_loss", "mink20", "mink20pp", "zlib"]].values[L]
K = sum((R[:, j] > np.quantile(R[y == 0, j], 0.99)) for j in range(4))
comps = {os.path.basename(f)[:-8]: np.load(f) for f in sorted(glob.glob(f"{D}/*_val.npy"))}
Z = {k: (rankdata(s) / len(s)) for k, s in comps.items()}        # rank-normalised over all 5,000 rows


def met(s, idx=None):
    yy, ss, kk = (y, s, K) if idx is None else (y[idx], s[idx], K[idx])
    auc = roc_auc_score(yy, ss); thr = np.quantile(ss[yy == 0], 0.99); hit = (ss > thr) & (yy == 1)
    nov = ((1 - kk / 4) * hit).sum() / yy.sum(); fp, tp, _ = roc_curve(yy, ss)
    return dict(auc=auc, tpr1=tp[fp <= .01].max(), nov=nov, S=(auc + nov) / 2)


def show(name, m):
    print(f"{name:44s} AUC {m['auc']:.4f} TPR1 {m['tpr1']:.3f} nov {m['nov']:.3f} S {m['S']:.4f}")


for k in comps:
    show(k, met(comps[k][L]))
rng = np.random.RandomState(0); half = rng.rand(L.sum()) < 0.5
grid = [0, .5, 1, 1.5, 2, 3]


def cv_blend(names):
    """pick weights on one half, score on the other; average both directions"""
    out = []
    for a_, b_ in [(half, ~half), (~half, half)]:
        best = None
        for w in itertools.product(grid, repeat=len(names)):
            if sum(w) == 0:
                continue
            s = sum(wi * Z[n][L] for wi, n in zip(w, names))
            m = met(s, a_)["S"]
            if best is None or m > best[0]:
                best = (m, w)
        s = sum(wi * Z[n][L] for wi, n in zip(best[1], names)); out.append((met(s, b_)["S"], best[1]))
    return np.mean([o[0] for o in out]), [o[1] for o in out]


names = list(comps)
for r in range(2, min(4, len(names)) + 1):
    for c in itertools.combinations(names, r):
        if len(grid) ** r > 2000:
            continue
        cv, ws = cv_blend(c)
        eq = met(sum(Z[n][L] for n in c))
        print(f"{'+'.join(c):60s} equal-w S {eq['S']:.4f} (AUC {eq['auc']:.4f} TPR1 {eq['tpr1']:.3f}) | CV S {cv:.4f} w {ws}")

for spec in [x.split("=", 1) for x in sys.argv[4:] if "=" in x]:
    name, parts = spec[0], [p.split(":") for p in spec[1].split(",")]
    s = sum(float(w) * Z[c] for c, w in parts); show("WRITE " + name, met(s[L]))
    pd.DataFrame({"sample_id": v.sample_id, "membership_score": s}).to_csv(f"sub_{name}.csv", index=False)
