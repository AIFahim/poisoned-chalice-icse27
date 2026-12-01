"""Rehearse S2 (runtime LoRA on the target) on a stand-in hidden model.

Checkpoint selection uses labeled-val fold 0; metrics are reported on fold 1 only (honest).
The same stratified folds as s2_rehearsal.py, so scores can be blended with the probe's
cross-fitted fold-1 scores afterwards. Writes full validation scores to <out>.npy.
"""
import sys, os, json, argparse, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s2_lora import train_lora
from sklearn.metrics import roc_auc_score, roc_curve
from transformers import AutoTokenizer
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--budget-min", type=float, default=600); ap.add_argument("--max-len", type=int, default=512)
ap.add_argument("--rank", type=int, default=64); ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--depth", type=float, default=0.5); ap.add_argument("--pool", default="mean"); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
tr = pd.read_csv("data/train.csv"); va = pd.read_csv("data/validation.csv")
if a.limit: tr = tr.sample(a.limit, random_state=0)
lab = va.membership.notna().values; L = np.where(lab)[0]
y = (va.membership == "member").values.astype(np.float32)
lang = va.sample_id.str.split("-").str[0].values
rng = np.random.RandomState(0); fold = np.zeros(len(L), int)
keys = np.array([f"{lang[i]}{y[i]}" for i in L])
for g in np.unique(keys):
    ii = np.where(keys == g)[0]; rng.shuffle(ii); fold[ii[len(ii) // 2:]] = 1
sel, tst = L[fold == 0], L[fold == 1]
tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None: tok.pad_token = tok.eos_token or tok.unk_token
score, info = train_lora(a.model, tok, tr.content.tolist(), (tr.membership == "member").values,
                         va.content.values[sel].tolist(), y[sel], a.budget_min * 60, max_len=a.max_len, rank=a.rank,
                         lr=a.lr, depth=a.depth, pool=a.pool)
s = score(va.content.tolist()); np.save(a.out + ".npy", s)
fp, tp, _ = roc_curve(y[tst], s[tst])
info.update(test_auc=roc_auc_score(y[tst], s[tst]), test_tpr1=float(tp[fp <= 0.01].max()))
print("LORA_RESULT", json.dumps(info), flush=True)
json.dump(info, open(a.out + ".json", "w"))
