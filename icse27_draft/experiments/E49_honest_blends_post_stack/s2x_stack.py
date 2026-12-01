"""Stacking experiment: learn a combiner over component scores + target zero-shot statistics.

Fit on the 2,500 revealed validation rows with repeated stratified 5-fold CV; every printed number is
out-of-fold (a row is scored by a combiner that never saw its label). Components themselves never saw a
validation label. Learners: logistic regression, HistGradientBoosting; optional novelty-weighted training
(members the reference attacks already catch count less, mirroring the metric).
"""
import sys, glob, os, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

D, ATT, VAL = sys.argv[1:4]
v = pd.read_csv(VAL); v["content"] = v.content.fillna("")
L = v.membership.notna().values; y = (v.membership[L] == "member").values.astype(int)
A = pd.read_csv(ATT)[["neg_loss", "mink20", "mink20pp", "zlib"]].values
R = A[L]; K = sum((R[:, j] > np.quantile(R[y == 0, j], 0.99)) for j in range(4))
lang = v.sample_id.str.split("-").str[0].values


def langnorm(s):
    out = np.zeros(len(s))
    for k in np.unique(lang):
        m = lang == k; out[m] = rankdata(s[m]) / m.sum()
    return out


comps = {os.path.basename(f)[:-8]: np.load(f).astype(float) for f in sorted(glob.glob(f"{D}/*_val.npy"))}


def met(s, yy=y, kk=K):
    auc = roc_auc_score(yy, s); thr = np.quantile(s[yy == 0], 0.99); hit = (s > thr) & (yy == 1)
    nov = ((1 - kk / 4) * hit).sum() / yy.sum(); fp, tp, _ = roc_curve(yy, s)
    return auc, tp[fp <= .01].max(), nov, (auc + nov) / 2


def oof(X, learner, novw=0.0, reps=3):
    """mean OOF metrics over `reps` shuffles of 5-fold CV (scores are averaged per repetition)"""
    res = []
    for r in range(reps):
        s = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, y):
            w = np.ones(len(tr))
            if novw:
                w = np.where(y[tr] == 1, (1 - K[tr] / 4) * novw + (1 - novw), 1.0)
            m = learner();
            try:
                m.fit(X[tr], y[tr], **({"logisticregression__sample_weight": w} if hasattr(m, "steps") else {"sample_weight": w}))
            except TypeError:
                m.fit(X[tr], y[tr])
            s[te] = m.predict_proba(X[te])[:, 1]
        res.append(met(s))
    return np.mean(res, 0)


LR = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
GB = lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                            l2_regularization=1.0)
ln = np.log1p(v.content.str.len().values)
langoh = pd.get_dummies(lang).values.astype(float)


def feats(names, norm=True, zs=True, meta=True):
    cols = [(langnorm(comps[n]) if norm else rankdata(comps[n]) / len(comps[n])) for n in names]
    if zs:
        cols += [langnorm(A[:, j]) for j in range(4)]
    X = np.column_stack(cols)
    if meta:
        X = np.column_stack([X, ln, langoh])
    return X[L]


def show(tag, m):
    print(f"{tag:58s} AUC {m[0]:.4f} TPR1 {m[1]:.3f} nov {m[2]:.3f} S {m[3]:.4f}", flush=True)


base = ["cl34_pre", "qw32_pre", "ds67_icse"]
for t in ["t_sc3b"]:
    show("rank-avg cl34+qw32 (langnorm), reference", met((langnorm(comps['cl34_pre']) + langnorm(comps['qw32_pre']))[L]))
    for names in [base[:2], base, base[:2] + [t], base + [t]]:
        for zs in [False, True]:
            for meta in [False, True]:
                X = feats(names, zs=zs, meta=meta)
                tag = "+".join(names) + (" +zs" if zs else "") + (" +meta" if meta else "")
                show("LR " + tag, oof(X, LR))
                show("GB " + tag, oof(X, GB))
                show("GB-nov " + tag, oof(X, GB, novw=1.0))
