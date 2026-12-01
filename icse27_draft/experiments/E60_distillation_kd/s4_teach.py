"""Offline distillation labels: the five shipped helpers (0.747 package) score an unlabelled pool of code files.

The pool is a language-stratified sample of the FSE-2026 archive (652k files, no exact overlap with train.csv or
validation.csv). The helpers' raw scores are z-scored on the train.csv selection rows (md5 % 33 == 0, never used
to train any helper), averaged, and mapped to a probability by a logistic fit on those rows' labels. The
target model can then be trained on train.csv + this pool with soft labels; at run time only the target runs.
Writes <out>/teach_<n>.parquet (content, lang, p, per-helper z-scores) and prints the teacher's selection AUC.
Usage: python src/s4_teach.py --pkg /scratch/25275311/s2pkg --fse <parquet> --data <dir> --n-per-lang 12000
"""
import os, sys, gc, hashlib, argparse, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s2_lora import train_lora
from s2_extract import load_tok
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--pkg", required=True); ap.add_argument("--fse", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--n-per-lang", type=int, default=12000); ap.add_argument("--out", default="/scratch/25275311/s4")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
log = lambda *x: print(*x, flush=True)

f = pd.read_parquet(a.fse)
pool = pd.concat([g.sample(n=min(a.n_per_lang, len(g)), random_state=0) for _, g in f.groupby("lang")]).reset_index(drop=True)
tr = pd.read_csv(f"{a.data}/train.csv").dropna(subset=["membership", "content"])
sel = tr[[int(hashlib.md5(str(x).encode()).hexdigest(), 16) % 33 == 0 for x in tr.sample_id]]
ysel = (sel.membership == "member").values.astype(int)
texts = pool.content.fillna("").astype(str).tolist() + sel.content.astype(str).tolist(); nP = len(pool)
log(f"pool {nP} FSE files, {len(sel)} selection rows")

Z = {}
for n in sorted(os.path.basename(p)[:-3] for p in os.listdir(f"{a.pkg}/adapters") if p.endswith(".pt")):
    raw = f"{a.out}/teach_raw_{n}.npy"
    if not os.path.exists(raw):                       # resumable: one helper at a time
        ck = torch.load(f"{a.pkg}/adapters/{n}.pt", map_location="cpu", weights_only=False)
        mp = os.path.join(a.pkg, ck["model_path"]); cfg = {k: v for k, v in ck["config"].items() if k != "score_chunks"}
        sc, hinfo = train_lora(mp, load_tok(mp), ["x"], np.zeros(1, np.float32), ["x"], np.zeros(1), 3600, dtype=torch.bfloat16,
                               device="cuda:0", log=log, init_state=ck["lora_head_state"], skip_train=True, **cfg)
        np.save(raw, np.asarray(sc(texts), np.float64)); del sc, hinfo, ck; gc.collect(); torch.cuda.empty_cache()
    s = np.load(raw); mu, sd = s[nP:].mean(), s[nP:].std() + 1e-9; Z[n] = (s - mu) / sd
    log(f"helper {n}: selection AUC {roc_auc_score(ysel, s[nP:]):.4f}")
T = np.mean(list(Z.values()), 0)
lr = LogisticRegression(C=1.0).fit(T[nP:, None], ysel); p = lr.predict_proba(T[:, None])[:, 1]
log(f"teacher (mean z) selection AUC {roc_auc_score(ysel, T[nP:]):.4f}; pool mean p {p[:nP].mean():.3f}")
out = pool[["content", "lang"]].copy(); out["p"] = p[:nP]
for n, z in Z.items():
    out[f"z_{n}"] = z[:nP]
out.to_parquet(f"{a.out}/teach_{nP}.parquet"); log("wrote", f"{a.out}/teach_{nP}.parquet")
