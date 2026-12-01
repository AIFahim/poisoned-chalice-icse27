"""step2_build_variants_xbb.py - cross-backbone variant of step2_build_variants.py.

Builds the 30-view per-language transductive LR vmean for backbone B from its
self-contained featcache (_work/xbb_featcache.npz). Output: _work/xbb_vmean.npz
['mean'] (5000,).

DIFFERENCE vs the incumbent step2: POOL (per-pool width = model hidden_size) is
auto-derived from the featcache's last dim (3 pools * H), so this works for ANY
backbone -- StarCoder2-3b (H=3072) or Qwen2.5-Coder-3B (H=2048) or
deepseek-coder-6.7b (H=4096) -- without editing a hardcoded constant.

HONESTY: exactly the same as the incumbent path. The transductive LR is fit on
(train + revealed) using only labels the organizers supply at runtime. No
frozen Stage-1 artifact, no truth injection.
"""
import os, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

VALCSV = os.environ.get('PC_VALCSV', '/home/zhangchuang4/pc_run/work/validation.csv')
FEAT = os.environ.get('PC_FEATCACHE', '_work/xbb_featcache.npz')
VCACHE = os.environ.get('PC_VCACHE', '_work/xbb_view_scores.npz')
VMEAN_OUT = os.environ.get('PC_VMEAN_OUT', '_work/xbb_vmean.npz')
LR_C = float(os.environ.get('PC_LR_C', '10.0'))

V = pd.read_csv(VALCSV)
SIDS = V['sample_id'].astype(str).values
lab = V.set_index('sample_id')['membership']
yv = (lab.reindex(SIDS) == 'member').astype(int).values
rev = lab.reindex(SIDS).notna().values
LANG_VA = np.array([s.split('-')[0].lower() for s in SIDS])
LANGS = sorted(set(LANG_VA))

zf = np.load(FEAT, allow_pickle=True)
Ftr = zf['Ftr'].astype(np.float32); Fva = zf['Fva'].astype(np.float32)
ytr = zf['ytr'].astype(int); lang_k = np.asarray(zf['lang_k']).astype(str)
SC_SIDS = np.asarray(zf['VA_IDS']).astype(str)
# ---- POOL auto-derive: feat last dim = 3 pools * H -------------------------
POOL = Fva.shape[2] // 3
assert Fva.shape[2] == 3 * POOL, (Fva.shape[2], POOL)
print('features', Ftr.shape, Fva.shape, 'POOL=%d (H of backbone B)' % POOL,
      'sids match:', (SC_SIDS == SIDS).all(), flush=True)
nL = Fva.shape[1]

def prank(v):
    o = np.zeros(len(v))
    for L in np.unique(LANG_VA):
        m = LANG_VA == L
        t = np.argsort(np.argsort(v[m]))
        o[m] = (t + 0.5) / m.sum()
    return o

# ---------- 30-view per-lang NO-PCA mean probe (vmean) ----------
view_scores = {}
if os.path.exists(VCACHE):
    zc = np.load(VCACHE, allow_pickle=True)
    view_scores = {tuple(int(t) for t in k.split('_')): zc[k] for k in zc.keys()}
    print('resumed %d cached views from %s' % (len(view_scores), VCACHE))
for li in range(nL):
    for p in range(3):
        if (li, p) in view_scores:
            continue
        a, b = p * POOL, (p + 1) * POOL
        Xtr = np.asarray(Ftr[:, li, a:b], dtype=np.float32)
        Xva = np.asarray(Fva[:, li, a:b], dtype=np.float32)
        out = np.full(len(SIDS), np.nan)
        for L in LANGS:
            mtr = (lang_k == L); mva = (LANG_VA == L)
            rev_loc = rev[mva]
            if mtr.sum() < 20 or rev_loc.sum() < 5:
                continue
            sc = StandardScaler().fit(Xtr[mtr])
            Xtrs = sc.transform(Xtr[mtr]); XvasL = sc.transform(Xva[mva])
            Xfit = np.vstack([Xtrs, XvasL[rev_loc]])
            yfit = np.concatenate([ytr[mtr], yv[mva][rev_loc]])
            if len(set(yfit.tolist())) < 2:
                continue
            clf = LogisticRegression(C=LR_C, max_iter=800, n_jobs=8)
            clf.fit(Xfit, yfit)
            out[mva] = clf.decision_function(XvasL)
        if np.isnan(out).any():
            sc = StandardScaler().fit(Xtr); Xtrs = sc.transform(Xtr); Xvas = sc.transform(Xva)
            Xfit = np.vstack([Xtrs, Xvas[rev]]); yfit = np.concatenate([ytr, yv[rev]])
            clf = LogisticRegression(C=LR_C, max_iter=800, n_jobs=8); clf.fit(Xfit, yfit)
            g = clf.decision_function(Xvas); out[np.isnan(out)] = g[np.isnan(out)]
        view_scores[(li, p)] = out
        # BUGFIX 2026-10-06 (self-review): this used to be
        #   ('%d_%d' % a, b)  -> TypeError "not enough arguments for format string"
        # (the format has two %d but only `a` is given), which crashed on the FIRST
        # view save and made the whole backbone-B step2 impossible. The incumbent
        # builds a flat string key; do the same. `a`/`b` here are the unpacked
        # (li, p) keys of view_scores, NOT the pool slice bounds from above.
        _snap = {f'{a}_{b}': view_scores[(a, b)] for (a, b) in view_scores}
        np.savez_compressed(VCACHE, **_snap)
        a = roc_auc_score(yv[rev], out[rev])
        print('view li=%d p=%d revAUC=%.4f' % (li, p, a), flush=True)

keys = sorted(view_scores)
X = np.column_stack([prank(view_scores[k]) for k in keys])
sc_vmean = X.mean(1)
print('xbb-vmean revAUC = %.4f' % roc_auc_score(yv[rev], sc_vmean[rev]))
np.savez_compressed(VMEAN_OUT, mean=sc_vmean, VA_IDS=SIDS)
print('saved', VMEAN_OUT)
