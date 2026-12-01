"""Low-noise recipe comparison: 5-fold out-of-fold scores over ALL 51.5k labeled files.

The 2,500-row labeled validation set puts the 1%-FPR threshold on ~13 negatives, so TPR@1% (half
the metric) swung by +-0.03 S between near-identical recipes. Out-of-fold over 51.5k rows puts it
on ~250 negatives per fold-pooled threshold (25k negatives total) - an order of magnitude tighter.
Folds are stratified by language x label. Reports AUC, TPR@1%, novelty proxy, and S.
"""
import sys, os, json, argparse, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import rankdata
ap = argparse.ArgumentParser()
ap.add_argument("--prefix", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--configs", default="A,B,C,D,E,G"); ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--folds", type=int, default=5)
a = ap.parse_args()
import importlib.util
spec = importlib.util.spec_from_file_location("ent", os.path.join(os.path.dirname(os.path.abspath(__file__)), "s2_entry.py"))
sys.modules["s2_extract"] = __import__("s2_extract")
ent = importlib.util.module_from_spec(spec); spec.loader.exec_module(ent)
SC = ent.SCALARS


def load(split):
    m = pd.read_csv(f"{a.prefix}_{split}_meta.csv")
    d = {p: np.load(f"{a.prefix}_{split}_{p}.npy") for p in ("head", "mean", "mink")}
    d["sc"] = np.load(f"{a.prefix}_{split}_scalars.npy")
    fp_ = os.environ.get("FSD_PREFIX")
    if fp_:
        d["fsd"] = np.load(f"{fp_}_{split}_fsd.npy").astype(np.float32)
    rp = os.environ.get("RICH_PREFIX")
    if rp:
        for k in ("rich", "ffn", "hist", "grad"):
            d[k] = np.load(f"{rp}_{split}_{k}.npy")
        d["grad"] = np.log1p(np.abs(d["grad"]))
        d["small"] = np.concatenate([d["ffn"], d["hist"], d["grad"]], 1).astype(np.float32)
    return m, d


mt, Ft = load("train"); mv, Fv = load("validation")
meta = pd.concat([mt, mv]).reset_index(drop=True)
F = {k: np.concatenate([Ft[k], Fv[k]]) for k in Ft}
lab = meta.membership.notna().values.copy()
if os.environ.get("FSD_PREFIX"):          # rows used to fine-tune the FSD adapter must not be scored
    used = np.load(os.environ["FSD_PREFIX"] + "_fsd_used.npy"); lab[used] = False
y = (meta.membership == "member").values.astype(np.float32)
lang = meta.sample_id.str.split("-").str[0].values
L = np.where(lab)[0]; yL = y[L]
fold = np.zeros(len(L), int); rng = np.random.RandomState(0)
keys = np.array([f"{lang[i]}{y[i]}" for i in L])
for g in np.unique(keys):
    ii = np.where(keys == g)[0]; rng.shuffle(ii); fold[ii] = np.arange(len(ii)) % a.folds
i_ = {k: j for j, k in enumerate(SC)}
R = np.stack([-F["sc"][L, i_["nll"]], -F["sc"][L, i_["mink20"]], F["sc"][L, i_["minkpp20"]], -F["sc"][L, i_["zlib"]]], 1)
k = np.zeros(len(L))
for j in range(R.shape[1]):
    k += R[:, j] > np.quantile(R[yL == 0, j], 0.99)


def metrics(s):
    fp, tp, _ = roc_curve(yL, s); t1 = float(tp[fp <= 0.01].max())
    thr = np.quantile(s[yL == 0], 0.99); hit = (s > thr) & (yL == 1)
    nv = float(((1 - k / R.shape[1]) * hit).sum() / yL.sum()); auc = roc_auc_score(yL, s)
    return dict(auc=round(auc, 4), tpr1=round(t1, 4), nov=round(nv, 4), S=round((auc + nv) / 2, 4))


CFG = {   # pools, scalars, transductive, hardneg
    "A": (["head", "mink"], False, False, 0.0),
    "B": (["head", "mink"], False, True, 0.0),
    "C": (["head", "mink"], True, True, 0.0),
    "D": (["head", "mink"], False, True, 3.0),
    "E": (["head", "mink"], True, True, 3.0),
    "G": (["head"], False, True, 0.0),
    "H": (["head"], False, True, 3.0),
    "I": (["head", "mean", "mink"], False, True, 0.0),
    "R1": (["head", "mink", "rich"], True, True, 0.0),
    "R2": (["head", "mink", "small"], True, True, 0.0),
    "R3": (["head", "mink", "rich", "small"], True, True, 0.0),
    "R4": (["small"], True, True, 0.0),
    "R5": (["grad"], False, True, 0.0),
    "F1": (["head", "mink", "fsd"], True, True, 0.0),
    "F2": (["fsd"], True, True, 0.0),
}
OUT = {}; res = []
for c in a.configs.split(","):
    pools, use_sc, trans, hn = CFG[c]
    X = np.concatenate([np.asarray(F[p], np.float32) for p in pools] + ([ent.scal(F["sc"])] if use_sc else []), 1)
    mu = sd = None
    if trans:
        mu = X.mean(0); sd = X.std(0) + 1e-6
    oof = np.zeros(len(L))
    for f in range(a.folds):
        tr, te = L[fold != f], L[fold == f]
        acc = np.zeros(len(te))
        for s in range(a.seeds):
            # transductive: standardisation stats from train + test (+ unlabeled) rows
            p, _ = ent.fit_probe(X[tr], y[tr], X[te], seed=s, hardneg=hn, mu=mu, sd=sd)
            acc += rankdata(p) / len(p)
        oof[fold == f] = acc / a.seeds
    OUT[c] = oof; m = metrics(oof); m["cfg"] = c; res.append(m)
    print(f"  {a.tag} {c} {CFG[c]}  {m}", flush=True)
    del X
for x, yv in (("B", "D"), ("C", "E"), ("G", "H"), ("C", "R2"), ("C", "R3"), ("C", "F2")):
    if x in OUT and yv in OUT:
        m = metrics(OUT[x] + OUT[yv]); m["cfg"] = f"avg({x},{yv})"; res.append(m); print(f"  {a.tag} avg({x},{yv}) {m}", flush=True)
np.save(f"{a.prefix}_cv_oof.npy", np.stack([OUT[c] for c in sorted(OUT)]))
json.dump(res, open(f"/home/people/25275311/mia/s2r/cv_{a.tag}.json", "w"), indent=1)
print("CV_DONE", a.tag, flush=True)
