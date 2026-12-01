"""Blend test on the honest held-out fold: probe (trained on train + val fold 0) vs runtime LoRA
(checkpoint selected on val fold 0) vs rank blends. Same stratified folds as the rehearsal."""
import sys, os, numpy as np, pandas as pd, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import rankdata
prefix, lora_npy = sys.argv[1], sys.argv[2]
sys.modules["s2_extract"] = __import__("s2_extract")
spec = importlib.util.spec_from_file_location("ent", os.path.join(os.path.dirname(os.path.abspath(__file__)), "s2_entry.py"))
ent = importlib.util.module_from_spec(spec); spec.loader.exec_module(ent)
va = pd.read_csv("data/validation.csv", usecols=["sample_id", "membership"])
lab = va.membership.notna().values; L = np.where(lab)[0]; y = (va.membership == "member").values.astype(np.float32)
lang = va.sample_id.str.split("-").str[0].values
rng = np.random.RandomState(0); fold = np.zeros(len(L), int); keys = np.array([f"{lang[i]}{y[i]}" for i in L])
for g in np.unique(keys):
    ii = np.where(keys == g)[0]; rng.shuffle(ii); fold[ii[len(ii) // 2:]] = 1
sel, tst = L[fold == 0], L[fold == 1]
def F(split):
    return np.concatenate([np.load(f"{prefix}_{split}_{p}.npy").astype(np.float32) for p in ("head", "mink")]
                          + [ent.scal(np.load(f"{prefix}_{split}_scalars.npy"))], 1)
Xt = F("train"); Xv = F("validation"); mt = pd.read_csv(f"{prefix}_train_meta.csv")
yt = (mt.membership == "member").values.astype(np.float32)
X = np.concatenate([Xt, Xv[sel]]); Y = np.concatenate([yt, y[sel]])
A = np.concatenate([Xt, Xv]); mu = A.mean(0); sd = A.std(0) + 1e-6; del A
acc = np.zeros(len(tst))
for hn in (0.0, 3.0):
    for s in (0, 1, 2):
        p, _ = ent.fit_probe(X, Y, Xv[tst], seed=s, hardneg=hn, mu=mu, sd=sd); acc += rankdata(p) / len(p)
probe = acc / 6; lora = rankdata(np.load(lora_npy)[tst]) / len(tst); yt_ = y[tst]
sc = np.load(f"{prefix}_validation_scalars.npy")[tst]; i_ = {k: j for j, k in enumerate(ent.SCALARS)}
R = np.stack([-sc[:, i_["nll"]], -sc[:, i_["mink20"]], sc[:, i_["minkpp20"]], -sc[:, i_["zlib"]]], 1)
k = sum((R[:, j] > np.quantile(R[yt_ == 0, j], 0.99)) for j in range(4))
def m(s):
    fp, tp, _ = roc_curve(yt_, s); thr = np.quantile(s[yt_ == 0], 0.99); hit = (s > thr) & (yt_ == 1)
    nv = ((1 - k / 4) * hit).sum() / yt_.sum(); a = roc_auc_score(yt_, s)
    return f"AUC {a:.4f} TPR@1% {tp[fp<=0.01].max():.4f} nov {nv:.4f} S {(a+nv)/2:.4f}"
print("probe        ", m(probe)); print("lora         ", m(lora))
for w in (0.3, 0.5, 0.7):
    print(f"blend lora {w}", m(w * lora + (1 - w) * probe))
