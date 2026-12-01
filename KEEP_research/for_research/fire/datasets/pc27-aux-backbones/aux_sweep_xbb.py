"""aux_sweep_xbb.py - cross-backbone variant of aux_sweep_dir5.py.

Per-language whitened-cosine kNN aux for backbone B, from its self-contained
featcache (_work/xbb_featcache.npz). Output: _work/xbb_aux.npz with keys
'<mode>_NW<NW>_K<K>' e.g. 'best_NW256_K1'.

DIFFERENCE vs the incumbent aux_sweep: POOL auto-derived from the aux-cache last
dim (3 * H), so any backbone H works without a hardcoded constant. Read-only on
the backbone-B featcache; never touches the incumbent aux_full_private.npz.

The K=1 variant (best_NW256_K1) is what the incumbent recipe uses -- smaller K
generalizes better to hidden than K3, validated earlier on the incumbent.
"""
import os, numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

VALCSV = os.environ.get('PC_VALCSV', '/home/zhangchuang4/pc_run/work/validation.csv')
FEAT = os.environ.get('PC_FEATCACHE', '_work/xbb_featcache.npz')
AUX_OUT = os.environ.get('PC_AUX_OUT', '_work/xbb_aux.npz')

V = pd.read_csv(VALCSV)
SIDS = V['sample_id'].astype(str).values
lab = V.set_index('sample_id')['membership']
yva = (lab.reindex(SIDS) == 'member').astype(int).values
revealed = lab.reindex(SIDS).notna().values
LANG_VA = np.array([s.split('-')[0].lower() for s in SIDS])
LANGS = sorted(set(LANG_VA))

zf = np.load(FEAT, allow_pickle=True)
Ftr_aux = zf['Ftr_aux'].astype(np.float32)
Fva_aux = zf['Fva_aux'].astype(np.float32)
ytr = zf['ytr'].astype(int)
lang_k = np.asarray(zf['lang_k']).astype(str)
nAux = Ftr_aux.shape[1]
POOL = Fva_aux.shape[2] // 3                      # 3 pools * H -> POOL = H
print('nAux=%d POOL=%d (H of backbone B)' % (nAux, POOL), flush=True)
dev = 'cuda' if torch.cuda.is_available() else None

NWS = [256, 512]
KS = [1, 2, 3, 4, 5, 10]

def prank(v):
    o = np.zeros(len(v))
    for L in np.unique(LANG_VA):
        m = LANG_VA == L
        t = np.argsort(np.argsort(v[m]))
        o[m] = (t + 0.5) / m.sum()
    return o

def align_up(v):
    if roc_auc_score(yva[revealed], v[revealed]) < 0.5:
        v = -v
    return prank(v)

raw = {(NW, K): {L: [] for L in LANGS} for NW in NWS for K in KS}

for L in LANGS:
    vi = np.where(LANG_VA == L)[0]
    ti = np.where(lang_k == L)[0]
    rev_idx = vi[revealed[vi]]
    ref_lab = np.concatenate([ytr[ti], yva[rev_idx].astype(int)])
    mem = np.where(ref_lab == 1)[0]
    nm = np.where(ref_lab == 0)[0]
    for li_loc in range(nAux):
        for p in range(3):
            a, b = p * POOL, (p + 1) * POOL
            R = np.concatenate([Ftr_aux[ti, li_loc, a:b],
                                Fva_aux[rev_idx, li_loc, a:b]], 0).astype(np.float64)
            Q = Fva_aux[vi, li_loc, a:b].astype(np.float64)
            mu = R.mean(0); Rc = R - mu; Qc = Q - mu
            C = (Rc.T @ Rc) / max(1, len(Rc))
            w, Vv = np.linalg.eigh(C)
            order = np.argsort(-w)
            for NW in NWS:
                Vp = Vv[:, order[:NW]]
                Rw = Rc - (Rc @ Vp) @ Vp.T
                Qw = Qc - (Qc @ Vp) @ Vp.T
                Rw /= np.linalg.norm(Rw, axis=1, keepdims=True)
                Qw /= np.linalg.norm(Qw, axis=1, keepdims=True)
                Rg = torch.tensor(Rw, device=dev, dtype=torch.float32)
                Qg = torch.tensor(Qw, device=dev, dtype=torch.float32)
                S = (Qg @ Rg.T).half()
                for K in KS:
                    sm = torch.topk(S[:, mem], K, dim=1).values.mean(1).float().cpu().numpy()
                    sn = torch.topk(S[:, nm], K, dim=1).values.mean(1).float().cpu().numpy()
                    raw[(NW, K)][L].append(('a%d_p%d' % (li_loc, p), sm - sn))
    print('lang %-6s done' % L, flush=True)

variants = {}
for NW in NWS:
    for K in KS:
        for mode in ('best', 'top2'):
            aux = np.zeros(len(SIDS))
            for L in LANGS:
                vi = np.where(LANG_VA == L)[0]
                revL = np.where(revealed[vi])[0]
                scored = sorted(((roc_auc_score(yva[vi][revL], sc[revL]), sc)
                                 for _, sc in raw[(NW, K)][L]), key=lambda t: -t[0])
                if mode == 'best' or len(scored) < 2:
                    aux[vi] = scored[0][1]
                else:
                    aux[vi] = 0.5 * (scored[0][1] + scored[1][1])
            variants[(mode, NW, K)] = align_up(aux)
print('selection done', flush=True)

print('\n%-16s %10s' % ('variant', 'revAUC'))
rows = []
for (mode, NW, K), aux in variants.items():
    rows.append((roc_auc_score(yva[revealed], aux[revealed]), mode, NW, K, aux))
for ra, mode, NW, K, aux in sorted(rows, key=lambda t: -t[0]):
    print('%-16s %.6f' % ('%s_NW%d_K%d' % (mode, NW, K), ra))

np.savez_compressed(AUX_OUT,
                    **{('%s_NW%d_K%d' % (m, nw, k)): v for (m, nw, k), v in variants.items()})
print('saved', AUX_OUT)
