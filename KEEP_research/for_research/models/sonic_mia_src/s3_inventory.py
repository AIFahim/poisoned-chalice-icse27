"""Paper inventory for the main solution: honest score of every saved validation score file, and the training
config / info stored in every adapter checkpoint.
Usage: python src/s3_inventory.py <dir with *_val.npy and *.pt> <validation.csv> <scores_attacks_full.csv> [more .pt ...]
"""
import sys, glob, os, numpy as np, pandas as pd, torch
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


print("| score file | AUC | TPR@1%FPR | S (raw) | S (per-language rank) |")
print("|---|---|---|---|---|")
for f in sorted(glob.glob(f"{D}/*_val.npy")):
    s = np.load(f).astype(float)
    if s.shape != (len(v),):
        continue
    out = []
    for sc in (s[L], ln(s)[L]):
        a = roc_auc_score(y, sc); thr = np.quantile(sc[y == 0], 0.99); h = (sc > thr) & (y == 1)
        n = ((1 - K / 4) * h).sum() / y.sum(); fp, tp, _ = roc_curve(y, sc); out.append((a, tp[fp <= .01].max(), (a + n) / 2))
    print(f"| {os.path.basename(f)[:-8]} | {out[1][0]:.4f} | {out[1][1]:.3f} | {out[0][2]:.4f} | {out[1][2]:.4f} |")
print()
for f in sorted(glob.glob(f"{D}/*.pt")) + sys.argv[4:]:
    ck = torch.load(f, map_location="cpu", weights_only=False)
    cfg = {k: v_ for k, v_ in ck.get("config", {}).items() if k != "score_chunks"}
    info = {k: v_ for k, v_ in ck.get("info", {}).items() if not hasattr(v_, "__len__") or isinstance(v_, str) or len(v_) < 8}
    print(f"{os.path.basename(f)}: model={ck.get('model_path')} config={cfg} info={info}")
