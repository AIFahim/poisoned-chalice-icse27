"""Bootstrap confidence intervals for the main solution's judges and fusion, and a paired test fusion vs best judge.

Stratified bootstrap of the 2,500 revealed validation rows (members and non-members resampled separately, so each
replicate keeps the class balance), B replicates. For each judge and for the per-language rank average of all six:
95% percentile intervals of AUC, TPR@1%FPR and S (novelty against the four standard attacks, normalised by the
number of members as in every reported number and the paper's Eq. 1).
Paired: on the same replicates, the difference fusion - best single judge; reports its 95% interval and the
fraction of replicates where it is <= 0 (one-sided bootstrap p-value).
Usage: python src/s6_bootstrap.py <dir with *_val.npy> <validation.csv> <scores_attacks_full.csv> [--B 1000]
"""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve

D, VAL, ATT = sys.argv[1:4]; B = int(sys.argv[sys.argv.index("--B") + 1]) if "--B" in sys.argv else 1000
COMP = {"CodeLlama-34B": "cl34_pre", "Qwen2.5-Coder-32B": "qw32_pre", "Qwen2.5-Coder-14B": "qw14_icse",
        "DeepSeek-Coder-33B": "ds33_icse", "DeepSeek-Coder-6.7B": "ds67_icse", "Target (StarCoder2-7b)": "t_sc7b"}
v = pd.read_csv(VAL); L = v.membership.notna().values; y = (v.membership[L] == "member").values.astype(int)
lang = v.sample_id.str.split("-").str[0].values
R = pd.read_csv(ATT)[["neg_loss", "mink20", "mink20pp", "zlib"]].values[L]


def ln(s):
    o = np.zeros(len(s))
    for k in np.unique(lang):
        m = lang == k; o[m] = rankdata(s[m]) / m.sum()
    return o


SC = {n: ln(np.load(f"{D}/{f}_val.npy").astype(float))[L] for n, f in COMP.items()}
SC["Fusion (rank average of six)"] = np.mean([SC[n] for n in COMP], 0)


def metrics(s, yy, RR):
    """AUC, TPR@1%FPR, S; reference flags and thresholds recomputed on the (resampled) rows"""
    k = sum((RR[:, j] > np.quantile(RR[yy == 0, j], .99)).astype(int) for j in range(RR.shape[1]))
    a = roc_auc_score(yy, s); thr = np.quantile(s[yy == 0], .99); hit = (s > thr) & (yy == 1)
    w = 1 - k / RR.shape[1]; nov = (w * hit).sum() / (yy == 1).sum(); fp, tp, _ = roc_curve(yy, s)   # same as all reported numbers
    return a, tp[fp <= .01].max(), (a + nov) / 2


pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]; rng = np.random.RandomState(0)
point = {n: metrics(s, y, R) for n, s in SC.items()}
boot = {n: [] for n in SC}
for b in range(B):
    idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
    for n, s in SC.items():
        boot[n].append(metrics(s[idx], y[idx], R[idx]))
print(f"stratified bootstrap, B={B}, {len(pos)} members / {len(neg)} non-members")
print(f"{'judge':30s} {'AUC [95% CI]':>24s} {'TPR@1% [95% CI]':>24s} {'S [95% CI]':>24s}")
for n in SC:
    bb = np.array(boot[n]); lo, hi = np.percentile(bb, [2.5, 97.5], axis=0); p = point[n]
    print(f"{n:30s} " + " ".join(f"{p[i]:.3f} [{lo[i]:.3f}, {hi[i]:.3f}]".rjust(24) for i in range(3)))
best = max(COMP, key=lambda n: point[n][2])
d = np.array(boot["Fusion (rank average of six)"]) - np.array(boot[best])
lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
print(f"\nfusion - best single judge by S ({best}):")
for i, m in enumerate(("AUC", "TPR@1%", "S")):
    print(f"  {m:7s} diff {point['Fusion (rank average of six)'][i] - point[best][i]:+.3f}  95% CI [{lo[i]:+.3f}, {hi[i]:+.3f}]"
          f"  P(diff <= 0) = {(d[:, i] <= 0).mean():.3f}")
