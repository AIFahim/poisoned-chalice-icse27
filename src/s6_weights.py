"""Simple average vs weighted average for the main solution's six judges, measured honestly.

Weights are learned on one random half of the 2,500 revealed validation rows and scored on the other half
(stratified, repeated --reps times); a method's number is its average on the halves it was NOT fitted on.
Score: S = 1/2 (AUC + novelty), novelty = members caught at 1% FPR weighted by (1 - k/2), k = how many of the
competition's reference calls (SERSEM, CalibratedProbs columns) also flag the file; this tracks the leaderboard.
Usage: python src/s6_weights.py <dir with *_val.npy> <validation_with_baseline_predictions.csv> [--reps 50]
"""
import sys, itertools, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression

D, VAL = sys.argv[1], sys.argv[2]; REPS = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 50
COMP = ["cl34_pre", "qw32_pre", "qw14_icse", "ds33_icse", "ds67_icse", "t_sc7b"]
v = pd.read_csv(VAL); lang = v.sample_id.str.split("-").str[0].values; L = v.membership.notna().values
yall = (v.membership == "member").values.astype(int)
ref = {c: v[c].astype(str).str.lower().isin(["true", "1", "1.0"]).values.astype(int) for c in ("sersem_membership", "calibrated_probs_membership")}
K = ref["sersem_membership"] + ref["calibrated_probs_membership"]


def ln(s):
    o = np.zeros(len(s))
    for k in np.unique(lang):
        m = lang == k; o[m] = rankdata(s[m]) / m.sum()
    return o


R = np.stack([ln(np.load(f"{D}/{c}_val.npy").astype(float)) for c in COMP], 1)       # 5000 x 6 per-language ranks
idx = np.where(L)[0]; y = yall[idx]


def S(s, rows):
    yy = yall[rows]; a = roc_auc_score(yy, s); thr = np.quantile(s[yy == 0], .99); hit = (s > thr) & (yy == 1)
    nov = ((1 - K[rows] / 2) * hit).sum() / yy.sum(); fp, tp, _ = roc_curve(yy, s)
    return (a + nov) / 2, a, tp[fp <= .01].max()


grid = [np.array(w) / 10 for w in itertools.product(range(11), repeat=len(COMP)) if sum(w) == 10]
print(f"{len(grid)} weight vectors in the grid; {REPS} random 50/50 splits of the {len(idx)} revealed rows")
res = {m: [] for m in ["simple average", "logistic-regression weights", "grid-search weights (max S on fit half)",
                       "best single judge (picked on fit half)"] + [f"average without {c}" for c in COMP]}
W_lr, W_gs = [], []
rng = np.random.RandomState(0)
for r in range(REPS):
    a_, b_ = [], []
    for c in (0, 1):                                            # stratified halves
        p = rng.permutation(idx[y == c]); a_ += list(p[:len(p) // 2]); b_ += list(p[len(p) // 2:])
    A, B = np.array(a_), np.array(b_)
    res["simple average"].append(S(R[B].mean(1), B))
    lr = LogisticRegression(C=1.0).fit(R[A], yall[A]); w = np.clip(lr.coef_[0], 0, None); w = w / w.sum(); W_lr.append(w)
    res["logistic-regression weights"].append(S(R[B] @ w, B))
    best = max(grid, key=lambda w: S(R[A] @ w, A)[0]); W_gs.append(best)
    res["grid-search weights (max S on fit half)"].append(S(R[B] @ best, B))
    j = max(range(len(COMP)), key=lambda j: S(R[A][:, j], A)[0]); res["best single judge (picked on fit half)"].append(S(R[B][:, j], B))
    for j, c in enumerate(COMP):
        res[f"average without {c}"].append(S(np.delete(R[B], j, 1).mean(1), B))
print(f"\n{'method (scored on the half it was not fitted on)':48s}   S mean +- sd     AUC    TPR@1%")
for m, v_ in res.items():
    v_ = np.array(v_); print(f"{m:48s}  {v_[:, 0].mean():.4f} +- {v_[:, 0].std():.4f}  {v_[:, 1].mean():.4f}  {v_[:, 2].mean():.3f}")
d = np.array(res["grid-search weights (max S on fit half)"])[:, 0] - np.array(res["simple average"])[:, 0]
print(f"\ngrid weights minus simple average, per split: mean {d.mean():+.4f}, better in {(d > 0).mean():.0%} of splits")
print("average logistic-regression weights:", dict(zip(COMP, np.round(np.mean(W_lr, 0), 3))))
print("average grid-search weights:        ", dict(zip(COMP, np.round(np.mean(W_gs, 0), 3))))
print("grid-search weight spread (sd):     ", dict(zip(COMP, np.round(np.std(W_gs, 0), 3))))
print(f"\nall 2,500 revealed rows, simple average: S {S(R[idx].mean(1), idx)[0]:.4f} (this is the in-sample number)")
