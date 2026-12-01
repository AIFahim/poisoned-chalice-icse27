"""Model-targeted Stage-2 design, measured offline: frozen target attack signals + small calibrator.

Organiser (2026-10-28): the held-out model may be trained on different data than the original target,
so probes must target the MODEL, not the data; train.csv may be used to calibrate an attack.
So no classifier ever sees file content or hidden states here. Inputs are only the per-file scalar
attack signals of a frozen model (s2_extract SCALARS), optionally minus the same signals of a frozen
reference model, and train.csv labels only fit a low-capacity combiner over them.

Reports, on the 2,500 revealed validation rows (never used for fitting):
  raw      zero-training attacks (loss, Min-K, Min-K++, zlib) per model
  cal      logistic calibrator over the target's own signals
  ref      calibrator over target-minus-reference differences, for every reference
  transfer calibrator fitted on model A, applied unchanged to model B (does the weighting generalise?)
  noLM     the same calibrator over model-free length features only (the data-shortcut floor)
Usage: python src/s3_calib.py <feature dir> <data dir> <scores_attacks_full.csv>
"""
import sys, zlib, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

F, DATA, ATT = sys.argv[1], sys.argv[2], sys.argv[3]
MODELS = {"sc3b": "starcoder2-3b", "sc7b": "starcoder2-7b", "mel4b": "Mellum-4b-base",
          "smol17": "SmolLM2-1.7B", "smol3": "SmolLM3-3B-Base"}
SC = ["nll", "nll_head", "mink20", "minkpp20", "zlib", "ent", "top1", "nll_std", "ntok"]
SIG = [0, 1, 2, 3, 4, 5, 6, 7]                     # ntok is length, not model behaviour: excluded
RAW = {"loss": (0, -1), "mink20": (2, -1), "minkpp20": (3, -1), "zlib": (4, -1)}

v = pd.read_csv(f"{DATA}/validation.csv"); L = v.membership.notna().values
y = (v.membership[L] == "member").values.astype(int)
R = pd.read_csv(ATT)[["neg_loss", "mink20", "mink20pp", "zlib"]].values[L]
K = sum((R[:, j] > np.quantile(R[y == 0, j], 0.99)) for j in range(4))
lang = v.sample_id.str.split("-").str[0].values[L]


def S(s):
    a = roc_auc_score(y, s); thr = np.quantile(s[y == 0], 0.99); h = (s > thr) & (y == 1)
    n = ((1 - K / 4) * h).sum() / y.sum(); fp, tp, _ = roc_curve(y, s)
    return a, tp[fp <= .01].max(), (a + n) / 2


def show(tag, s):
    a, t, s_ = S(s); print(f"  {tag:34s} AUC {a:.4f}  TPR1 {t:.3f}  S {s_:.4f}", flush=True); return s_


X, Xv, ytr = {}, {}, None
for k, m in MODELS.items():
    X[k] = np.load(f"{F}/{m}_train_scalars.npy").astype(np.float64)
    Xv[k] = np.load(f"{F}/{m}_validation_scalars.npy").astype(np.float64)[L]
    if ytr is None:
        ytr = (pd.read_csv(f"{F}/{m}_train_meta.csv").membership == "member").values.astype(int)


def fit(A, Av, C=1.0):
    sc = StandardScaler().fit(A); lr = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(A), ytr)
    return lr.decision_function(sc.transform(Av)), (sc, lr)


print("== raw zero-training attacks (no labels used)")
for k in MODELS:
    for n, (j, sg) in RAW.items():
        show(f"{k} {n}", sg * Xv[k][:, j])

print("== calibrator over the target's own signals (train.csv labels)")
cal = {}
for k in MODELS:
    cal[k] = fit(X[k][:, SIG], Xv[k][:, SIG]); show(f"{k} cal", cal[k][0])

print("== calibrator over target-minus-reference differences")
for k in MODELS:
    for r in MODELS:
        if r == k: continue
        D, Dv = X[k][:, SIG] - X[r][:, SIG], Xv[k][:, SIG] - Xv[r][:, SIG]
        show(f"{k} - ref {r}", fit(D, Dv)[0])
        show(f"{k} + (- ref {r}) both", fit(np.hstack([X[k][:, SIG], D]), np.hstack([Xv[k][:, SIG], Dv]))[0])

print("== transfer: weights fitted on A, applied unchanged to B")
for a_ in MODELS:
    sc, lr = cal[a_][1]
    for b in MODELS:
        if b != a_:
            show(f"fit {a_} -> apply {b}", lr.decision_function(sc.transform(Xv[b][:, SIG])))

print("== model-free floor: same calibrator over length only")
tr = pd.read_csv(f"{DATA}/train.csv").dropna(subset=["membership"])
def lenf(df):
    c = df.content.fillna("").astype(str)
    return np.c_[np.log1p(c.str.len()), np.log1p(c.str.count("\n")),
                 [len(zlib.compress(t.encode("utf-8", "ignore"))) / max(1, len(t)) for t in c]]
show("noLM length+compressibility", fit(lenf(tr), lenf(v[L]))[0])
show("noLM ntok only", fit(X["sc3b"][:, [8]], Xv["sc3b"][:, [8]])[0])
