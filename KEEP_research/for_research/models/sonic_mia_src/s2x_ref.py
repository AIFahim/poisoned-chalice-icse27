"""Train (or just load) a LoRA classifier on a code LLM and score validation.csv, for honest held-out tests.

Training rows: ICSE train.csv minus the hash-selection rows (used to pick the best step), optionally plus the
FSE-2026 archive (deduplicated against ICSE train AND all 5,000 validation files by src/... fse_clean.py).
No validation row is ever trained on, so the printed validation metrics are an unseen-data estimate.
Writes <out>/<name>.pt (adapter, same format as s2_ref_pretrain.py) and <out>/<name>_val.npy (5,000 scores).
"""
import os, sys, json, argparse, hashlib, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s2_lora import train_lora
from s2_extract import load_tok
from sklearn.metrics import roc_auc_score, roc_curve

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--out", default="/scratch/25275311/s2r/x")
ap.add_argument("--fse", default="0", help="0 = none, 'all', or a row count (stratified random subset)")
ap.add_argument("--fse-path", default="/scratch/25275311/s2r/fse_clean.parquet")
ap.add_argument("--rank", type=int, default=64); ap.add_argument("--max-len", type=int, default=512)
ap.add_argument("--depth", type=float, default=0.5); ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--budget-h", type=float, default=18)
ap.add_argument("--max-steps", type=int, default=None); ap.add_argument("--eval-every", type=int, default=1000)
ap.add_argument("--train-chunk", default="first")
ap.add_argument("--hardneg", type=float, default=0.0); ap.add_argument("--init", default=None)
ap.add_argument("--score-chunks", type=int, default=0)
ap.add_argument("--fse-probe", type=int, default=0, help="also score this many FSE rows per split")
ap.add_argument("--data",default="/home/people/25275311/mia/data")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--pool", default="mean")
ap.add_argument("--preproc", default="none", help="none | nocomment | ws (applied to train AND scored texts)")
ap.add_argument("--abort-below", type=float, default=None, help="restart with the next seed if selection AUC at the "
                "first evaluation is below this (stuck start); up to --retries restarts")
ap.add_argument("--retries", type=int, default=3)
ap.add_argument("--distill", default=None, help="parquet from src/s4_teach.py: extra files with soft labels p")
ap.add_argument("--distill-n", type=int, default=0, help="use only this many distillation rows (0 = all)")
ap.add_argument("--view", default="head", help="which part of each file the classifier reads (train AND score): "
                "head = start of file, tail = last --view-chars characters, mid = the middle --view-chars characters")
ap.add_argument("--view-chars", type=int, default=2000)
ap.add_argument("--pseudo", type=float, default=0.0, help="self-training: from epoch 2 add this fraction of the "
                "unlabelled validation files at each end of the score range as pseudo-labels (0 = off)")
ap.add_argument("--val-fold", type=int, default=-1, help="0/1: also train on the revealed validation rows of the "
                "OTHER md5 half and report metrics on this half only (honest estimate of training on revealed rows)")
a = ap.parse_args()
log = lambda *x: print(*x, flush=True)
import re
_CM = re.compile(r"/\*.*?\*/|(?<![:\"'])//[^\n]*|^\s*#(?!\[|!)[^\n]*", re.S | re.M)


def prep(t):
    t = "" if t is None or (isinstance(t, float) and t != t) else str(t)
    if a.preproc == "nocomment":           # crude cross-language comment strip, then drop blank lines
        t = "\n".join(l for l in _CM.sub("", t).split("\n") if l.strip())
    elif a.preproc == "ws":                # normalise indentation/trailing space, drop blank lines
        t = "\n".join(" ".join(l.split()) for l in t.split("\n") if l.strip())
    n = a.view_chars                       # ~4 chars/token on code: 2,000 chars ~ the 512-token window
    if a.view == "tail" and len(t) > n:
        t = t[-n:]
    elif a.view == "mid" and len(t) > n:
        i = (len(t) - n) // 2; t = t[i:i + n]
    return t

tr = pd.read_csv(f"{a.data}/train.csv").dropna(subset=["membership", "content"])
sel = np.array([int(hashlib.md5(str(x).encode()).hexdigest(), 16) % 33 == 0 for x in tr.sample_id])
ytr = (tr.membership == "member").values.astype(np.float32)
X, Y = [prep(t) for t in tr.content.values[~sel]], ytr[~sel]
if a.fse != "0":
    f = pd.read_parquet(a.fse_path)
    if a.fse != "all":
        f = f.sample(n=min(int(a.fse), len(f)), random_state=0)
    X += f.content.tolist(); Y = np.r_[Y, (f.membership == "member").values.astype(np.float32)]
v = pd.read_csv(f"{a.data}/validation.csv")
vfold = np.array([int(hashlib.md5(str(x).encode()).hexdigest(), 16) % 2 for x in v.sample_id])
if a.val_fold >= 0:                          # revealed rows of the other half join training
    m = v.membership.notna().values & (vfold != a.val_fold)
    X += [prep(t) for t in v.content.fillna("").values[m]]; Y = np.r_[Y, (v.membership[m] == "member").values.astype(np.float32)]
if a.distill:                                # offline teacher soft labels on extra unlabelled files
    d = pd.read_parquet(a.distill)
    if a.distill_n:
        d = d.sample(n=min(a.distill_n, len(d)), random_state=0)
    X += [prep(t) for t in d.content.fillna("")]; Y = np.r_[Y, d.p.values.astype(np.float32)]
log(f"train rows {len(X)} (members {Y.mean():.3f}), selection rows {int(sel.sum())}")

tok = load_tok(a.model)
init = None
cfg = dict(epochs=a.epochs, max_len=a.max_len, depth=a.depth, rank=a.rank, lr=a.lr, hardneg=a.hardneg,
           train_chunk=a.train_chunk, score_chunks=1, seed=a.seed, pool=a.pool)
if a.pseudo > 0:
    cfg.update(pseudo_texts=[prep(t) for t in v.content.fillna("")], pseudo_frac=a.pseudo)
if a.init:                                   # score-only: rebuild the adapter exactly as it was trained
    ck = torch.load(a.init, map_location="cpu"); init = ck["lora_head_state"]
    cfg.update({k: v for k, v in ck.get("config", {}).items() if k in cfg})
    if a.score_chunks:
        cfg["score_chunks"] = a.score_chunks
    log("init config", cfg)
for attempt in range(a.retries + 1):
    score, info = train_lora(a.model, tok, X, Y, [prep(t) for t in tr.content.values[sel]], ytr[sel], a.budget_h * 3600,
                             dtype=torch.bfloat16, device="cuda:0", eval_every=a.eval_every, max_steps=a.max_steps,
                             log=log, init_state=init, skip_train=init is not None,
                             abort_below=None if init is not None or attempt == a.retries else a.abort_below, **cfg)
    if not info.get("aborted"):
        break
    del score, info; import gc; gc.collect(); torch.cuda.empty_cache()
    cfg["seed"] += 100; log(f"retry {attempt + 1} with seed {cfg['seed']}")
os.makedirs(a.out, exist_ok=True)
meta = {k: v for k, v in info.items() if k not in ("embed", "state")}
if init is None:
    torch.save({"lora_head_state": info["state"], "config": {k: x for k, x in cfg.items() if k != "pseudo_texts"},
                "model_path": a.model, "info": meta},
               f"{a.out}/{a.name}.pt")

s = np.asarray(score([prep(t) for t in v.content.fillna("")]), np.float64)
np.save(f"{a.out}/{a.name}_val.npy", s)

# ---- honest metrics on the 2,500 revealed rows (never trained on) ----
L = v.membership.notna().values & ((vfold == a.val_fold) if a.val_fold >= 0 else True); y = (v.membership[L] == "member").values.astype(int); sL = s[L]
R = pd.read_csv("/home/people/25275311/mia/scores_attacks_full.csv")       # SC2-3b reference attacks, val order
R = R[["neg_loss", "mink20", "mink20pp", "zlib"]].values[L]     # k uses the scored rows' own 1% thresholds
k = sum((R[:, j] > np.quantile(R[y == 0, j], 0.99)) for j in range(R.shape[1]))
thr = np.quantile(sL[y == 0], 0.99); hit = (sL > thr) & (y == 1)
nov = float(((1 - k / R.shape[1]) * hit).sum() / y.sum()); auc = roc_auc_score(y, sL)
fp, tp, _ = roc_curve(y, sL)
res = dict(name=a.name, auc=round(auc, 4), tpr1=round(float(tp[fp <= .01].max()), 4), nov=round(nov, 4),
           S=round((auc + nov) / 2, 4), sel_auc=info["best_auc"], best_step=info["best_step"], minutes=info["minutes"])
log("RESULT", json.dumps(res))

if a.fse_probe:                              # how well does this adapter transfer to the FSE-2026 archive?
    f = pd.read_parquet(a.fse_path)
    for sp, g in f.groupby("split"):
        g = g.sample(n=min(a.fse_probe, len(g)), random_state=1)
        z = np.asarray(score(g.content.tolist()), np.float64); yy = (g.membership == "member").values
        per = {l: round(roc_auc_score(yy[g.lang.values == l], z[g.lang.values == l]), 3) for l in sorted(g.lang.unique())}
        log(f"FSE {sp}: n={len(g)} member rate {yy.mean():.3f} AUC {roc_auc_score(yy, z):.4f} {per}")
