"""Leave-one-model-out Stage 2 rehearsal: score probe recipes on a stand-in "hidden" model.

Stage 2 = unseen target model + unseen files. We emulate it by featurising train.csv/validation.csv
with a model we did NOT tune on, training every recipe on train (+ labeled val where the recipe
uses it) and scoring on labeled validation files, which are disjoint from train.

Leak control: any component that trains on labeled validation rows (the 'nov' probe, or the
rich probe's val augmentation) is CROSS-FITTED: 2 stratified folds of the labeled val rows,
train on one, score the other. The Stage 1 lesson was that these components read AUC~1.0 when
scored on their own training rows.

Metric proxy: S = 1/2(AUC + novelty), novelty computed exactly as the competition defines it,
with the reference attacks replaced by the loss-family attacks on the SAME model (Loss, Min-K,
Min-K++, zlib) -- the published reference set is Loss/MinK/PAC/CalProbs/SERSEM on the hidden
model, which this approximates.
"""
import sys, json, time, argparse, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import rankdata

ap = argparse.ArgumentParser()
ap.add_argument("--prefix", required=True, help="<prefix>_{train,validation}_{pool}.npy")
ap.add_argument("--tag", required=True)
ap.add_argument("--variants", default="all")
ap.add_argument("--out", default=None)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
SC = ("nll", "nll_head", "mink20", "minkpp20", "zlib", "ent", "top1", "nll_std", "ntok")


def load(split):
    m = pd.read_csv(f"{a.prefix}_{split}_meta.csv")
    d = {p: np.load(f"{a.prefix}_{split}_{p}.npy", mmap_mode="r") for p in ("head", "mean", "mink")}
    d["sc"] = np.load(f"{a.prefix}_{split}_scalars.npy")
    return m, d


mt, Ft = load("train"); mv, Fv = load("validation")
ytr = (mt.membership == "member").values.astype(np.float32)
lab = mv.membership.notna().values
yv_all = (mv.membership == "member").values.astype(np.float32)
L = np.where(lab)[0]; yL = yv_all[L]
lang = mv.sample_id.str.split("-").str[0].values
rng = np.random.RandomState(0)
fold = np.zeros(len(L), int)                         # stratified by language x label
for g in np.unique([f"{lang[i]}{yv_all[i]}" for i in L]):
    ii = np.where(np.array([f"{lang[i]}{yv_all[i]}" for i in L]) == g)[0]
    rng.shuffle(ii); fold[ii[len(ii) // 2:]] = 1


def scal(sc):
    """scalar block -> features (log ntok, everything else as is)"""
    s = sc.copy(); s[:, -1] = np.log1p(s[:, -1]); return s


def feats(F, pools, use_sc):
    blocks = [np.asarray(F[p], dtype=np.float32) for p in pools]
    if use_sc:
        blocks.append(scal(F["sc"]))
    return np.concatenate(blocks, 1)


def tpr_at(y, s, f=0.01):
    fp, tp, _ = roc_curve(y, s); return float(tp[fp <= f].max())


# ---------------- reference attacks -> novelty weights ----------------
def ref_scores(sc):
    i = {k: j for j, k in enumerate(SC)}
    return np.stack([-sc[:, i["nll"]], -sc[:, i["mink20"]], sc[:, i["minkpp20"]], -sc[:, i["zlib"]]], 1)


def flagged(y, R, f=0.01):
    """k_i: how many reference attacks flag each row at their own 1%-FPR threshold"""
    k = np.zeros(len(y))
    for j in range(R.shape[1]):
        thr = np.quantile(R[y == 0, j], 1 - f)
        k += R[:, j] > thr
    return k


Rv = ref_scores(Fv["sc"][L]); kv = flagged(yL, Rv); NREF = Rv.shape[1]


def novelty(y, s, k, f=0.01):
    thr = np.quantile(s[y == 0], 1 - f)
    hit = (s > thr) & (y == 1)
    return float(((1 - k / NREF) * hit).sum() / (y == 1).sum())


def report(name, s):
    auc = roc_auc_score(yL, s); t = tpr_at(yL, s); nv = novelty(yL, s, kv)
    r = dict(variant=name, auc=round(auc, 4), tpr1=round(t, 4), nov=round(nv, 4), S=round((auc + nv) / 2, 4))
    print(f"  {name:34s} AUC {auc:.4f}  TPR@1% {t:.4f}  nov {nv:.4f}  S {r['S']:.4f}", flush=True)
    RES.append(r); return r


# ---------------- probe ----------------
def fit(X, y, Xs_eval, seed=0, hidden=1024, w=None, hardneg=0.0, epochs=60, patience=8, lr=1e-3, wd=1e-4,
        mu=None, sd=None):
    if mu is None:
        mu = X.mean(0); sd = X.std(0) + 1e-6
    torch.manual_seed(seed); r = np.random.RandomState(seed)
    idx = r.permutation(len(X)); cut = int(0.9 * len(X)); tri, vai = idx[:cut], idx[cut:]
    Xt = torch.tensor((X[tri] - mu) / sd, device=dev); yt = torch.tensor(y[tri], device=dev)
    wt = torch.tensor(w[tri] if w is not None else np.ones(len(tri), np.float32), device=dev)
    Xe = torch.tensor((X[vai] - mu) / sd, device=dev); ye = y[vai]
    d = X.shape[1]
    net = (nn.Sequential(nn.Dropout(0.2), nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(0.4), nn.Linear(hidden, 1))
           if hidden else nn.Sequential(nn.Dropout(0.2), nn.Linear(d, 1))).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    best = -1; st = None; pat = 0; bs = 1024
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xt), device=dev)
        for b in range(0, len(Xt), bs):
            j = perm[b:b + bs]; z = net(Xt[j]).squeeze(1); yy = yt[j]
            l = nn.functional.binary_cross_entropy_with_logits(z, yy, weight=wt[j], reduction="none")
            if hardneg > 0:                       # up-weight negatives that score in the top 5%
                with torch.no_grad():
                    neg = yy == 0
                    if neg.sum() > 20:
                        q = torch.quantile(z[neg].float(), 0.95)
                        hw = 1 + hardneg * ((z > q) & neg).float()
                    else:
                        hw = torch.ones_like(z)
                l = l * hw
            opt.zero_grad(); l.mean().backward(); opt.step()
        net.eval()
        with torch.no_grad():
            p = net(Xe).squeeze(1).float().cpu().numpy()
        auc = roc_auc_score(ye, p)
        if auc > best:
            best = auc; st = {k: v.clone() for k, v in net.state_dict().items()}; pat = 0
        else:
            pat += 1
            if pat >= patience:
                break
    net.load_state_dict(st); net.eval()
    outs = []
    with torch.no_grad():
        for Z in Xs_eval:
            outs.append(net(torch.tensor((Z - mu) / sd, device=dev)).squeeze(1).float().cpu().numpy())
    del Xt, Xe; torch.cuda.empty_cache()
    return outs, best


def crossfit(pools, use_sc, rich_val=True, nov=False, seeds=(0,), hidden=1024, w_fn=None, hardneg=0.0,
             transductive=False):
    """returns honest scores on the labeled val rows (rich, nov)"""
    Xtr = feats(Ft, pools, use_sc); Xv = feats(Fv, pools, use_sc)
    mu = sd = None
    if transductive:                               # standardise with train + ALL val (incl. unlabeled)
        A = np.concatenate([Xtr, Xv]); mu = A.mean(0); sd = A.std(0) + 1e-6; del A
    rich = np.zeros(len(L)); novs = np.zeros(len(L))
    for f in (0, 1):
        tr_v = L[fold != f]; te_v = L[fold == f]
        X = np.concatenate([Xtr, Xv[tr_v]]) if rich_val else Xtr
        y = np.concatenate([ytr, yv_all[tr_v]]) if rich_val else ytr
        w = w_fn(tr_v, rich_val) if w_fn else None
        acc = np.zeros(len(te_v))
        for s in seeds:
            (p,), _ = fit(X, y, [Xv[te_v]], seed=s, hidden=hidden, w=w, hardneg=hardneg, mu=mu, sd=sd)
            acc += rankdata(p) / len(p)
        rich[fold == f] = acc / len(seeds)
        if nov:
            (p,), _ = fit(Xv[tr_v], yv_all[tr_v], [Xv[te_v]], seed=1, hidden=256, patience=15, epochs=200,
                          mu=mu, sd=sd)
            novs[fold == f] = rankdata(p) / len(p)
        del X
    return rich, novs


RES = []
print(f"== {a.tag}: train {len(ytr)}  val labeled {len(L)}  ref-attack k>0 members: "
      f"{int(((kv > 0) & (yL == 1)).sum())}/{int(yL.sum())}", flush=True)
names = ["loss", "mink20", "minkpp20", "zlib"]
for j, n in enumerate(names):
    report(f"ref:{n}", Rv[:, j])

V = a.variants
t0 = time.time()
if V == "all" or "base" in V:
    # V0 = current Stage 2 notebook recipe (head pool, rich incl. val, + nov at 0.65)
    r, n = crossfit(["head"], False, nov=True)
    report("V0 head rich", r)
    report("V0 head rich+nov b.65", 0.65 * r + 0.35 * n)
    report("nov alone (head)", n)
if V == "all" or "pool" in V:
    r, _ = crossfit(["mink"], False); report("V1 mink", r)
    r, _ = crossfit(["mean"], False); report("V1 mean1024", r)
    r, _ = crossfit(["head", "mink"], False); report("V2 head+mink", r)
    r, _ = crossfit(["head", "mink"], True); report("V3 head+mink+sc", r)
if V == "all" or "lin" in V:
    r, _ = crossfit(["head", "mink"], True, hidden=0); report("V4 linear head+mink+sc", r)
if V == "all" or "full" in V:
    # the candidate full recipe: bag 3 seeds, + nov blend sweep, + transductive, + hard negatives
    r, n = crossfit(["head", "mink"], True, nov=True, seeds=(0, 1, 2))
    report("V5 bag3 rich", r)
    for b in (0.8, 0.65, 0.5):
        report(f"V5 bag3 rich+nov b{b}", b * r + (1 - b) * n)
    rt, nt = crossfit(["head", "mink"], True, nov=True, seeds=(0, 1, 2), transductive=True)
    report("V7 transductive rich", rt)
    report("V7 transductive rich+nov b.65", 0.65 * rt + 0.35 * nt)
    rh, _ = crossfit(["head", "mink"], True, seeds=(0, 1, 2), hardneg=3.0)
    report("V6 hardneg rich", rh)
    report("V6 hardneg+nov b.65", 0.65 * rh + 0.35 * n)
    report("V6 avg(rich,hardneg)+nov", 0.65 * (0.5 * r + 0.5 * rh) + 0.35 * n)
    # novelty-weighted: members the reference attacks already catch count less (w = 1 - k/N)
    ktr = flagged(ytr, ref_scores(Ft["sc"])); kva = flagged(yv_all[L], Rv)
    kvfull = np.zeros(len(yv_all)); kvfull[L] = kva
    def wfn(tr_v, rv, a_=1.0):
        k = np.concatenate([ktr, kvfull[tr_v]]) if rv else ktr
        y = np.concatenate([ytr, yv_all[tr_v]]) if rv else ytr
        return np.where(y == 1, 1 - a_ * k / NREF, 1.0).astype(np.float32)
    rw, _ = crossfit(["head", "mink"], True, seeds=(0, 1, 2), w_fn=wfn)
    report("V8 novweighted rich", rw)
    report("V8 novweighted+nov b.65", 0.65 * rw + 0.35 * n)
    report("V9 avg(rich,hardneg,novw)+nov", 0.65 * ((r + rh + rw) / 3) + 0.35 * n)
if "r2" in V:
    P = ["head", "mink"]
    def bag(**kw):
        r, _ = crossfit(P if "pools" not in kw else kw.pop("pools"), False, **kw); return r
    R = {}
    R["T"] = bag(seeds=(0, 1, 2), transductive=True); report("R2 T bag3", R["T"])
    R["TH3"] = bag(seeds=(0, 1, 2), transductive=True, hardneg=3.0); report("R2 T+hardneg3 bag3", R["TH3"])
    R["TH6"] = bag(seeds=(0, 1, 2), transductive=True, hardneg=6.0); report("R2 T+hardneg6 bag3", R["TH6"])
    R["TH1"] = bag(seeds=(0, 1, 2), transductive=True, hardneg=1.0); report("R2 T+hardneg1 bag3", R["TH1"])
    report("R2 avg(T,TH3)", (R["T"] + R["TH3"]) / 2)
    R["T3p"] = bag(pools=["head", "mean", "mink"], seeds=(0, 1, 2), transductive=True, hardneg=3.0)
    report("R2 head+mean+mink T+H3", R["T3p"])
    R["Tnoval"] = bag(seeds=(0, 1, 2), transductive=True, hardneg=3.0, rich_val=False)
    report("R2 T+H3 train-only", R["Tnoval"])
    R["T5"] = bag(seeds=(0, 1, 2, 3, 4), transductive=True, hardneg=3.0); report("R2 T+H3 bag5", R["T5"])
    R["Th2k"] = bag(seeds=(0, 1, 2), transductive=True, hardneg=3.0, hidden=2048); report("R2 T+H3 h2048", R["Th2k"])
    np.save(f"{a.prefix}_r2_scores.npy", np.stack([R[k] for k in sorted(R)])); print("keys", sorted(R))
print(f"== {a.tag} done in {(time.time()-t0)/60:.1f} min", flush=True)
json.dump(RES, open(a.out or f"{a.prefix}_rehearsal.json", "w"), indent=1)
