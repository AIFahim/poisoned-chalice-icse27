"""Target-swap robustness of the 0.747 six-judge mix: put each available target classifier (and failure cases)
in the target slot and score the per-language rank average, leaderboard-style (novelty vs the competition's
SERSEM / CalibratedProbs True/False columns), on the 2,500 revealed validation rows.
Usage: python src/s6_target_swap.py <dir with *_val.npy> <validation_with_baseline_predictions.csv>
"""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

D, VAL = sys.argv[1:3]
v = pd.read_csv(VAL); lang = v.sample_id.str.split("-").str[0].values; L = v.membership.notna().values
y = (v.membership[L] == "member").values.astype(int)
K = sum(v[c].astype(str).str.lower().isin(["true"]).values.astype(int) for c in ("sersem_membership", "calibrated_probs_membership"))[L]


def ln(s):
    o = np.zeros(len(s))
    for k in np.unique(lang):
        m = lang == k; o[m] = rankdata(s[m]) / m.sum()
    return o


def S(s):
    s = s[L]; a = roc_auc_score(y, s); h = (s > np.quantile(s[y == 0], .99)) & (y == 1)
    return (a + ((1 - K / 2) * h).sum() / y.sum()) / 2


H = sum(ln(np.load(f"{D}/{c}_val.npy").astype(float)) for c in ["cl34_pre", "qw32_pre", "qw14_icse", "ds33_icse", "ds67_icse"])
print(f"{'target model in the 6th slot':40s} {'target alone S':>15s} {'6-judge mix S':>14s}")
print(f"{'none (5 helpers only)':40s} {'':>15s} {S(H / 5):14.4f}")
for name, f in [("StarCoder2-7b (used)", "t_sc7b"), ("StarCoder2-3b", "t_sc3b"), ("SmolLM2-1.7B", "t_smol17"),
                ("Mellum-4b", "t_mel4b"), ("Mellum-4b, failed training", "t2_mel4b_d100b")]:
    t = ln(np.load(f"{D}/{f}_val.npy").astype(float)); print(f"{name:40s} {S(t):15.4f} {S((H + t) / 6):14.4f}")
t = ln(np.random.RandomState(0).rand(len(v))); print(f"{'pure noise (training totally broken)':40s} {S(t):15.4f} {S((H + t) / 6):14.4f}")
