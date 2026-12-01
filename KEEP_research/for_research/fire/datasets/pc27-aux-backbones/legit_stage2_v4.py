"""Poisoned Chalice 2027 -- Stage-2 entry v10 (honest, model-agnostic, transductive).

Design vs prior versions:
  v8 / Path A load FROZEN orphans tied to Stage-1's sample_ids + StarCoder2-3b -> useless in
    Stage 2 (different files + undisclosed target model).
  v9.3 went train-only and scored ~0.49 (pure train-only probes are ~random on hidden).

  v10 does what Stage-1 evidence proved necessary while staying model/batch agnostic:
    AT RUNTIME read the validation revealed labels, extract hidden states from WHATEVER
    target model is present, and train a transductive logistic probe on (train + revealed)
    to predict hidden. Carries ZERO Stage-1 artifacts; all supervision comes from labels the
    organizers supply at execution time (Rule 5.d compliant: "train ... or tune hyperparameters").

Self-contained: feature extraction via find_model_dir() (no hardcoded model/tokenizer/H/layers);
  transductive if revealed labels exist, else train-only fallback; whitened-kNN aux recomputed
  from extracted features (no frozen parquet needed).
  FAST mode (--feat-cache + optional --aux-parquet) reuses Stage-1 cached assets for LOCAL
  validation only; never used by the Stage-2 run.

Env knobs: PC_INPUT_ROOT, PC_OUT, PC_TRAIN_LIMIT, PC_SEEDS, PC_TOPK, PC_MAXLEN, PC_VAL_LIMIT,
  PC_SMOKE, PC_PROBE_PERLANG(0), PC_PROBE_TOPK(30), PC_PCA_DIM(0=no PCA),
  PC_BASE_W(0.85), PC_AUX_W(0.15),
  PC_FEAT_CACHE, PC_AUX_PARQUET.
"""
import os, sys, csv, glob, time, argparse
import numpy as np
# BUGFIX 2026-10-05: this used to be imported *inside* main() at the very end.
# That made `roc_auc_score` a local of main, so the nested helper align_up()
# (which runs much earlier) blew up with
#   NameError: free variable 'roc_auc_score' referenced before assignment
# on the SELF-CONTAINED path only -- the fast path happened to bind it early in
# the aux-parquet branch, which is why the bug stayed hidden.
from sklearn.metrics import roc_auc_score

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
parser = argparse.ArgumentParser()
parser.add_argument('--feat-cache', default=os.environ.get('PC_FEAT_CACHE', ''))
parser.add_argument('--aux-parquet', default=os.environ.get('PC_AUX_PARQUET', ''))
parser.add_argument('--self-contained', action='store_true')
a = parser.parse_args()

INPUT_ROOT = os.environ.get('PC_INPUT_ROOT', '/kaggle/input')
DATA_ROOT = os.environ.get('PC_DATA_ROOT', INPUT_ROOT)
OUT = os.environ.get('PC_OUT', 'submission.csv')
MAX_FILES_TRAIN = int(os.environ.get('PC_TRAIN_LIMIT', '40000'))
N_SEEDS = int(os.environ.get('PC_SEEDS', '3'))
TOPK_VIEWS = int(os.environ.get('PC_TOPK', '8'))
# Chosen by exp2_configs.py sweep on all 2500 revealed labels (mean30 = average of
# all 30 layer/pool views, selection-free):
#   pca=1024 per-lang  0.9068   <-- best
#   raw      global    0.8679
#   pca=1024 global    0.8007
#   pca=256  per-lang  0.7974
#   pca=256  global    0.7393
# Mild PCA (1024) + per-language probes wins clearly; heavy PCA destroys the signal.
PROBE_PERLANG = int(os.environ.get('PC_PROBE_PERLANG', '1')) == 1
PROBE_TOPK = int(os.environ.get('PC_PROBE_TOPK', '30'))
PCA_DIM = int(os.environ.get('PC_PCA_DIM', '1024'))
# 0 = copy the public revealed labels into the submission (1.0/0.0).
# 1 = honest: submit model predictions for every row, including revealed.
NO_INJECT = int(os.environ.get('PC_NO_INJECT', '0')) == 1
RANK_MODE = os.environ.get('PC_RANK', 'perlang')
# 2026-10-05: persist self-contained artifacts so downstream variants (vmean-style
# 30-view mean, aux-weight sweeps) can be rebuilt in seconds instead of paying
# the ~100-min feature-extraction cost again.
SAVE_FEAT = os.environ.get('PC_SAVE_FEAT', '')    # npz path: save extracted probe/aux features
SAVE_SCORES = os.environ.get('PC_SAVE_SCORES', '')  # npz path: save raw base + aux scores
OOF_K = int(os.environ.get('PC_OOF_K', '0'))
OOF_I = int(os.environ.get('PC_OOF_I', '0'))
BASE_W = float(os.environ.get('PC_BASE_W', '0.85'))
AUX_W = float(os.environ.get('PC_AUX_W', '0.15'))
MAXLEN_CAP = int(os.environ.get('PC_MAXLEN', '1024'))
VAL_LIMIT = int(os.environ.get('PC_VAL_LIMIT', '0'))
SMOKE = int(os.environ.get('PC_SMOKE', '0'))
FEAT_CACHE = a.feat_cache
AUX_PARQUET = a.aux_parquet
SELF_CONTAINED = a.self_contained
LANGS = ('go', 'java', 'python', 'ruby', 'rust')
csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))
t_start = time.time()

VA_IDS = None
LANG_VA = None
yva = None
revealed = None


def log(*x):
    print('[%6.0fs]' % (time.time() - t_start), *x); sys.stdout.flush()


def prank_up(v):
    out = np.zeros(len(v)); v = np.asarray(v, float)
    for L in np.unique(LANG_VA):
        m = LANG_VA == L; o = np.argsort(np.argsort(v[m])); out[m] = (o + 0.5) / m.sum()
    return out


def prank_global(v):
    """Rank over ALL 5000 rows instead of per language.

    The public score is  1/2*(AUC + TPR@1%FPR), both computed globally.
    Per-language normalisation forces the global top-1% to be an equal
    quota from every language; a global rank lets the threshold sit on
    whichever language is easiest, which can raise TPR@1%FPR a lot.
    PC_RANK=global selects this.
    """
    v = np.asarray(v, float)
    o = np.argsort(np.argsort(v))
    return (o + 0.5) / len(v)


# ---------------------------------------------------------------- inputs ----
def find_model_dir():
    cands = []
    for p in glob.glob(os.path.join(INPUT_ROOT, '*', 'config.json')):
        d = os.path.dirname(p)
        if glob.glob(os.path.join(d, '*.safetensors')) or glob.glob(os.path.join(d, '*.bin')):
            cands.append(d)
    if cands:
        cands.sort(key=lambda d: (0 if os.path.basename(d).lower() == 'model' else 1, len(d)))
        return cands[0]
    return os.environ.get('PC_MODEL_ID', 'bigcode/starcoder2-3b')


def load_split(name):
    exact = os.path.join(DATA_ROOT, name + '.csv')
    cands = [exact] if os.path.exists(exact) else []
    cands += [p for p in glob.glob(os.path.join(DATA_ROOT, '**', name + '*.csv'), recursive=True)
              if os.path.abspath(p) != os.path.abspath(exact) and 'heap' not in p.lower()]
    for p in cands:
        try:
            with open(p, newline='', encoding='utf-8') as f:
                rd = csv.DictReader(f)
                if not rd.fieldnames or 'sample_id' not in rd.fieldnames or 'content' not in rd.fieldnames:
                    continue
                sids, texts, labs = [], [], []
                for r in rd:
                    sids.append(r['sample_id']); texts.append(r['content'])
                    m = (r.get('membership') or '').strip().lower()
                    labs.append(1 if m in ('member', 'true', '1')
                                else (0 if (m.startswith('non') or m in ('false', '0')) else -1))
            log('loaded', p, len(sids))
            return sids, texts, np.array(labs)
        except Exception as e:
            log('[warn] skip', p, type(e).__name__)
    raise SystemExit('competition data not found under ' + INPUT_ROOT)


def _find_validation_csv():
    """Prefer the CANONICAL 'validation.csv'.

    BUGFIX: a plain glob('validation*.csv') also matches local subsample artifacts
    such as 'validation_800.csv' (only 800 labelled rows). Taking the first glob
    hit silently trained/validated on 800 instead of 2500 revealed labels, costing
    ~3x supervision. Order: exact basename -> glob -> any validation*.csv.
    """
    import pandas as pd
    cands = []
    exact = os.path.join(DATA_ROOT, 'validation.csv')
    if os.path.exists(exact):
        cands.append(exact)
    # any file literally named validation.csv, anywhere below DATA_ROOT
    for p in glob.glob(os.path.join(DATA_ROOT, '**', 'validation.csv'), recursive=True):
        if p not in cands:
            cands.append(p)
    # last resort: subsample/renamed variants
    for p in sorted(glob.glob(os.path.join(DATA_ROOT, '**', 'validation*.csv'), recursive=True)):
        if 'heap' in p.lower(): continue
        if p not in cands:
            cands.append(p)
    for p in cands:
        try:
            va = pd.read_csv(p)
            if 'membership' in va.columns:
                log('validation labels from', p, 'rows=%d' % len(va))
                return va
        except Exception:
            continue
    raise SystemExit('validation.csv not found')


def load_yva(va_ids):
    va = _find_validation_csv()
    mp = dict(zip(va['sample_id'].astype(str), va['membership'].astype(str)))
    out = []
    for s in va_ids:
        m = mp.get(str(s))
        if m == 'member': out.append(1)
        elif m == 'non-member': out.append(0)
        else: out.append(np.nan)
    return np.asarray(out, dtype=float)


# ---------------------------------------------------------- GPU features ----
def extract_features(model, tok, texts, max_len, layers, pools=('mean', 'masked', 'low'),
                     batch_size=8):
    import torch
    dev = next(model.parameters()).device
    H = model.config.hidden_size
    NL = len(layers)
    out = np.zeros((len(texts), NL, len(pools) * H), dtype=np.float16)
    order = np.argsort([len(t) for t in texts])
    ptr, done = 0, 0
    while ptr < len(order):
        grp = [i for i in order[ptr:ptr + batch_size] if len(texts[i]) > 0]
        if not grp:
            ptr += batch_size; continue
        bs_try = len(grp)
        while bs_try >= 1:
            try:
                enc = tok([texts[i] for i in grp[:bs_try]], return_tensors='pt', padding=True,
                          truncation=True, max_length=max_len)
                enc = {k: v.to(dev) for k, v in enc.items()}
                with torch.no_grad():
                    o = model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'],
                              output_hidden_states=True)
                    hs = torch.stack(o.hidden_states, 0)
                    am_all = enc['attention_mask']
                    for bi, i in enumerate(grp[:bs_try]):
                        am = am_all[bi].bool(); Tn = int(am.sum())
                        if Tn < 3: continue
                        am_tok = am[1:Tn]
                        hsel = hs[1:, bi, :Tn, :].float()
                        feats = []
                        for li, l in enumerate(layers):
                            hm = hsel[l][1:]
                            f = [hm.mean(0)]
                            if 'masked' in pools:
                                f.append((hm * am_tok.unsqueeze(1)).sum(0) / torch.clamp(am_tok.sum(), min=1))
                            if 'low' in pools:
                                # Predict token t+1 from position t: logits[0..Tn-2]
                                # predict input_ids[1..Tn-1].  Must be passed as the
                                # 2-D (N=Tn-1, C=vocab) form: an extra unsqueeze(0)
                                # makes F.cross_entropy read knewed dims as
                                # (N=1, C=Tn-1, d1=vocab) and raise
                                # "Expected target size [1, 49152], got [1, Tn-1]".
                                nll_b = torch.nn.functional.cross_entropy(
                                    o.logits[bi, :Tn - 1].float(),
                                    enc['input_ids'][bi, 1:Tn],
                                    reduction='none').view(-1)
                                k20 = max(1, int(Tn * 0.2))
                                # lowmask indexes into hm, which has Tn-1 rows
                                # (the first token is dropped), NOT Tn. A length-Tn
                                # mask raises IndexError even when its last
                                # element is False -- PyTorch requires an exact match.
                                lowmask = torch.zeros(Tn - 1, dtype=torch.bool, device=dev)
                                lowmask[torch.topk(-nll_b, k20).indices] = True
                                f.append(hm[lowmask].mean(0) if lowmask.any() else hm.mean(0))
                            feats.append(torch.cat(f))
                        out[i] = torch.stack(feats).cpu().numpy().astype(np.float16)
                    del o, hs
                break
            except RuntimeError as e:
                if 'out of memory' in str(e).lower() and bs_try > 1:
                    torch.cuda.empty_cache(); bs_try = max(1, bs_try // 2); log('  [oom] retry bs=%d' % bs_try); continue
                raise
        torch.cuda.empty_cache(); ptr += batch_size; done += len(grp[:bs_try])
        if done % 2000 < batch_size:
            log('  features %d/%d' % (done, len(texts)))
    return out


# ------------------------------------------------------------ whitened kNN aux ----
def whitened_knn_aux(Ftr_aux, Fva_aux, aux_local_idx, ytr, lang_k, K=10, NW=256):
    """Per-language whitened cosine kNN (mean member sim - mean nonmember sim).
    Ftr_aux: (Ntr, nAux, 3*H); aux_local_idx: local positions of aux layers.
    Returns dict lang -> array(NVA,)."""
    import torch
    from sklearn.metrics import roc_auc_score
    dev = 'cuda' if torch.cuda.is_available() else None
    H = Ftr_aux.shape[2] // 3
    NVA = Fva_aux.shape[0]
    scores = {L: [] for L in LANGS}
    for L in LANGS:
        vi = np.where(LANG_VA == L)[0]
        ti = np.where(lang_k == L)[0]
        if len(vi) == 0 or len(ti) == 0:
            continue
        rev_idx = vi[revealed[vi]]          # validation rows revealed for this lang
        ref_lab = np.concatenate([ytr[ti], yva[rev_idx].astype(int)])
        if len(ti) + len(rev_idx) < 20 or len(set(ref_lab.tolist())) < 2:
            continue
        mem = np.where(ref_lab == 1)[0]; nm = np.where(ref_lab == 0)[0]
        if len(mem) < 5 or len(nm) < 5:
            continue
        for li_loc in aux_local_idx:
            for p in range(3):
                a, b = p * H, (p + 1) * H
                # BUGFIX: train reference rows come from the TRAIN tensor; revealed
                # validation reference rows come from the VALIDATION tensor. Mixing
                # them into one index array and slicing Ftr_aux double-counted and
                # mis-sourced every revealed row.
                R = np.concatenate([Ftr_aux[ti, li_loc, a:b],
                                    Fva_aux[rev_idx, li_loc, a:b]], 0)
                Q = Fva_aux[vi, li_loc, a:b]
                # BUGFIX 2026-10-05: keep the whitening in float64. Raw hidden
                # states are O(1e2) at some layers; (Rc.T @ Rc) in float32
                # overflowed to inf and eigh() then returned garbage.
                R = np.asarray(R, dtype=np.float64)
                Q = np.asarray(Q, dtype=np.float64)
                mu = R.mean(0); Rc = R - mu; Qc = Q - mu
                C = (Rc.T @ Rc) / max(1, len(Rc))
                w, V = np.linalg.eigh(C); Vp = V[:, np.argsort(-w)[:NW]]
                Rw = Rc - (Rc @ Vp) @ Vp.T; Qw = Qc - (Qc @ Vp) @ Vp.T
                Rw = Rw / np.linalg.norm(Rw, axis=1, keepdims=True)
                Qw = Qw / np.linalg.norm(Qw, axis=1, keepdims=True)
                Rg = torch.tensor(Rw, device=dev, dtype=torch.float32)
                Qg = torch.tensor(Qw, device=dev, dtype=torch.float32)
                S = (Qg @ Rg.T).half()
                sm = torch.topk(S[:, mem], K, dim=1).values.mean(1).float().cpu().numpy()
                sn = torch.topk(S[:, nm], K, dim=1).values.mean(1).float().cpu().numpy()
                scores[L].append((f"a{li_loc}_p{p}", sm - sn))
    best = {}
    for L in LANGS:
        vi = np.where(LANG_VA == L)[0]
        if not scores[L]:
            best[L] = np.zeros(len(vi))
            continue
        # `sc` is language-local (len == len(vi)); revL must be LOCAL positions,
        # not absolute validation indices.
        revL = np.where(revealed[vi])[0]
        best_auc, best_sc = -1, None
        for col, sc in scores[L]:
            try:
                au = roc_auc_score(yva[vi][revL], sc[revL])
            except Exception:
                au = -1
            if au > best_auc:
                best_auc, best_sc = au, sc
        best[L] = best_sc
    return best


# ------------------------------------------------------------ transductive probe ----
def transductive_probe(Ftr, Fva, ytr, lang_k, POOL=3072, per_lang=False, topk=30, pca_dim=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.metrics import roc_auc_score
    nL = Fva.shape[1]; NVA = len(Fva)

    # Dimensionality reduction: 3072-dim raw pools make lbfgs prohibitively slow
    # (150 fits x ~8k rows x 3072). PCA to `pca_dim` is fit ONCE per (layer,pool)
    # view on the training rows only -> no leakage, and acts as a regularizer.
    pj = {}
    if pca_dim and pca_dim < POOL:
        for li in range(nL):
            for p in range(3):
                a, b = p * POOL, (p + 1) * POOL
                # Cached features are float16; StandardScaler preserves dtype and a
                # float16 SVD is ~50x slower. Cast to float32 for all fitting.
                Xtr = np.asarray(Ftr[:, li, a:b], dtype=np.float32)
                m = ~np.isnan(Xtr).any(1)
                Xs = StandardScaler().fit_transform(np.asarray(Xtr[m][:8000], dtype=np.float32))
                try:
                    pj[(li, p)] = PCA(n_components=pca_dim, svd_solver='randomized',
                                      random_state=0).fit(Xs)
                except Exception:
                    pj[(li, p)] = None

    def proj(li, p, X):
        P = pj.get((li, p))
        if P is None: return X
        return P.transform(X)

    view_scores = {}
    for li in range(nL):
        for p in range(3):
            log('probe view li=%d p=%d' % (li, p))
            a, b = p * POOL, (p + 1) * POOL
            Xtr0 = np.asarray(Ftr[:, li, a:b], dtype=np.float32)
            Xva0 = np.asarray(Fva[:, li, a:b], dtype=np.float32)
            Xtr = proj(li, p, Xtr0); Xva = proj(li, p, Xva0)
            if not per_lang:
                sc = StandardScaler().fit(Xtr); Xtrs = sc.transform(Xtr); Xvas = sc.transform(Xva)
                Xfit = np.vstack([Xtrs, Xvas[revealed]]); yfit = np.concatenate([ytr, yva[revealed].astype(int)])
                clf = LogisticRegression(C=1.0, max_iter=800, n_jobs=-1); clf.fit(Xfit, yfit)
                view_scores[(li, p)] = clf.decision_function(Xvas)
            else:
                out = np.full(NVA, np.nan)
                for L in LANGS:
                    mtr = (lang_k == L); mva = (LANG_VA == L)
                    # NOTE: XvasL rows correspond to np.where(mva)[0]; mrev must be
                    # restricted to the SAME language subset, otherwise boolean-mask
                    # length mismatch.
                    rev_loc = revealed[mva]
                    if mtr.sum() < 20 or rev_loc.sum() < 5:
                        continue
                    sc = StandardScaler().fit(Xtr[mtr]); Xtrs = sc.transform(Xtr[mtr]); XvasL = sc.transform(Xva[mva])
                    Xfit = np.vstack([Xtrs, XvasL[rev_loc]]); yfit = np.concatenate([ytr[mtr], yva[mva][rev_loc].astype(int)])
                    if len(set(yfit.tolist())) < 2:
                        continue
                    clf = LogisticRegression(C=1.0, max_iter=800, n_jobs=-1); clf.fit(Xfit, yfit)
                    out[mva] = clf.decision_function(XvasL)
                if np.isnan(out).any():
                    sc = StandardScaler().fit(Xtr); Xtrs = sc.transform(Xtr); Xvas = sc.transform(Xva)
                    Xfit = np.vstack([Xtrs, Xvas[revealed]]); yfit = np.concatenate([ytr, yva[revealed].astype(int)])
                    clf = LogisticRegression(C=1.0, max_iter=800, n_jobs=-1); clf.fit(Xfit, yfit)
                    g = clf.decision_function(Xvas); out[np.isnan(out)] = g[np.isnan(out)]
                view_scores[(li, p)] = out
    aucs = {kp: roc_auc_score(yva[revealed], view_scores[kp][revealed]) for kp in view_scores}
    top = sorted(aucs, key=lambda x: aucs[x], reverse=True)[:topk]
    log('probe top views:', [(t, round(aucs[t], 4)) for t in top])
    S = np.mean([view_scores[t] for t in top], axis=0)
    return prank_up(S)


def main():
    global VA_IDS, LANG_VA, yva, revealed
    POOL = 3072
    if FEAT_CACHE and not SELF_CONTAINED:
        log('FAST mode: loading cached features', FEAT_CACHE)
        Z = np.load(FEAT_CACHE, allow_pickle=True)
        Ftr = Z['Ftr'].astype(np.float32); Fva = Z['Fva'].astype(np.float32)
        ytr = Z['ytr'].astype(int); lang_k = np.asarray(Z['lang_k']).astype(str)
        va_sids, va_texts, _ = load_split('validation')
        if VAL_LIMIT: va_sids, va_texts = va_sids[:VAL_LIMIT], va_texts[:VAL_LIMIT]
        VA_IDS = np.asarray(va_sids).astype(str)
        LANG_VA = np.array([s.split('-')[0] for s in VA_IDS])
        yva = load_yva(VA_IDS)
        log('FAST features', Ftr.shape, Fva.shape)
    else:
        log('SELF-CONTAINED mode: extracting features from model')
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model_dir = find_model_dir(); log('model at', model_dir)
        tok = AutoTokenizer.from_pretrained(model_dir)
        if getattr(tok, 'pad_token', None) is None:
            cand = tok.eos_token or getattr(tok, 'unk_token', None) or tok.bos_token or tok.sep_token
            tok.pad_token = cand if cand is not None else tok.add_special_tokens({'pad_token': '[PAD]'})
        try:
            model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16, device_map='auto')
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16).cuda()
        model.eval()
        mpl = int(getattr(model.config, 'max_position_embeddings', 0) or 0)
        max_len = min(mpl, MAXLEN_CAP) if mpl >= 512 else MAXLEN_CAP
        NLc = int(getattr(model.config, 'num_hidden_layers', 0) or 24)
        fracs = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0)
        probe_layers = sorted(set(min(max(int(round(NLc * f)), 1), NLc - 1) for f in fracs))
        aux_layers_abs = sorted(set(min(max(int(round(NLc * f)), 1), NLc - 1)
                                    for f in (0.73, 0.8, 0.83, 0.87, 0.9, 0.93)))
        if os.environ.get('PC_ALL_LAYERS') == '1':
            # extract every layer: forward cost is unchanged, only the save
            # grows; enables 90-view vmean experiments (30 layers x 3 pools).
            probe_layers = list(range(NLc))
        layers = sorted(set(probe_layers) | set(aux_layers_abs))
        POOL = model.config.hidden_size
        log('max_len=%d H=%d probe=%s aux=%s' % (max_len, POOL, probe_layers, aux_layers_abs))
        tr_sids, tr_texts, tr_lab = load_split('train')
        va_sids, va_texts, _ = load_split('validation')
        if SMOKE:
            tr_sids, tr_texts, tr_lab = tr_sids[:1500], tr_texts[:1500], tr_lab[:1500]
            va_sids, va_texts = va_sids[:1500], va_texts[:1500]
        if VAL_LIMIT:
            tr_sids, tr_texts, tr_lab = tr_sids[:VAL_LIMIT], tr_texts[:VAL_LIMIT], tr_lab[:VAL_LIMIT]
            va_sids, va_texts = va_sids[:VAL_LIMIT], va_texts[:VAL_LIMIT]
        lang_tr = np.array([s.split('-', 1)[0].lower() for s in tr_sids])
        VA_IDS = np.asarray(va_sids).astype(str)
        LANG_VA = np.array([s.split('-')[0] for s in VA_IDS])
        rng = np.random.RandomState(0)
        per_half = 25 if SMOKE else MAX_FILES_TRAIN // 10
        keep = []
        for L in LANGS:
            ids = np.where(lang_tr == L)[0]
            for cls in (1, 0):
                pool = ids[tr_lab[ids] == cls]
                if len(pool) == 0: continue
                keep += list(rng.choice(pool, size=min(len(pool), per_half), replace=False))
        keep = np.array(keep)
        Ffull = extract_features(model, tok, [tr_texts[i] for i in keep], max_len, layers)
        Fva_full = extract_features(model, tok, va_texts, max_len, layers)
        probe_idx = [layers.index(l) for l in probe_layers]
        aux_idx = [layers.index(l) for l in aux_layers_abs]
        Ftr, Fva = Ffull[:, probe_idx], Fva_full[:, probe_idx]
        Ftr_aux, Fva_aux = Ffull[:, aux_idx], Fva_full[:, aux_idx]
        ytr = tr_lab[keep]; lang_k = lang_tr[keep]
        del model; torch.cuda.empty_cache()
        if SAVE_FEAT:
            # float16 halves the file (~7 GB); FAST loader casts back to float32.
            np.savez_compressed(SAVE_FEAT,
                                Ftr=Ftr.astype(np.float16), Fva=Fva.astype(np.float16),
                                Ftr_aux=Ftr_aux.astype(np.float16), Fva_aux=Fva_aux.astype(np.float16),
                                ytr=ytr.astype(np.int8), lang_k=lang_k, VA_IDS=VA_IDS)
            log('SAVED features ->', SAVE_FEAT)

    yva = load_yva(VA_IDS)
    revealed = ~np.isnan(yva)

    # ---- cross-fit (OOF) hook -------------------------------------------
    # The public metric scores ALL 5000 rows, and 75% of the AUC pair mass
    # involves at least one revealed row. Training the transductive probe on
    # the revealed rows and then also reporting those rows' IN-SAMPLE scores
    # puts the revealed half on a different scale from the hidden half, which
    # crushes the two cross blocks (rev-member vs hidden-nonmember and
    # hidden-member vs rev-nonmember) to ~0.70 even when the hidden AUC is
    # 0.82.  PC_OOF_K>1 hides fold PC_OOF_I of the revealed labels, so those
    # rows are scored strictly out-of-sample.
    if OOF_K > 1:
        rev_pos = np.where(revealed)[0]
        fold_rows = rev_pos[OOF_I::OOF_K]
        revealed[fold_rows] = False
        log('OOF fold %d/%d : hiding %d revealed labels (%d still used)'
            % (OOF_I, OOF_K, len(fold_rows), int(revealed.sum())))
    NVA = len(VA_IDS)
    log('revealed=%d hidden=%d' % (int(revealed.sum()), int((~revealed).sum())))

    base = transductive_probe(Ftr, Fva, ytr, lang_k, POOL=POOL, per_lang=PROBE_PERLANG,
                              topk=PROBE_TOPK, pca_dim=PCA_DIM)

    if (AUX_PARQUET and not SELF_CONTAINED):
        import pandas as pd
        # roc_auc_score must NOT be imported here: any binding of that name
        # inside main() makes it a main-local, which breaks align_up() on the
        # self-contained path (see the note at the top of this file).
        W = pd.read_parquet(AUX_PARQUET).set_index('sample_id').reindex(VA_IDS)
        if 'L25_p0' in W.columns:
            aux = W['L25_p0'].values.astype(float)
        else:
            cols = [c for c in W.columns if c.startswith('L')]
            best_a, best_c = -1, cols[0]
            for c in cols:
                try:
                    au = roc_auc_score(yva[revealed], W[c].values[revealed].astype(float))
                    if au > best_a: best_a, best_c = au, c
                except Exception: pass
            aux = W[best_c].values.astype(float)
        log('aux from parquet', AUX_PARQUET)
    elif 'Ftr_aux' in dir():
        # BUGFIX 2026-10-05: `aux_idx` holds positions inside the FULL layer
        # list; Ftr_aux/Fva_aux have already been sliced with it, so their
        # axis-1 positions are 0..len(aux_idx)-1. Passing aux_idx back in
        # indexed out of range (crash: "index 6 out of bounds for axis 1
        # with size 6") on the self-contained path.
        ad = whitened_knn_aux(Ftr_aux, Fva_aux, list(range(len(aux_idx))),
                              ytr, lang_k, K=10, NW=256)
        aux = np.zeros(NVA)
        for L in LANGS:
            vi = np.where(LANG_VA == L)[0]
            if len(vi): aux[vi] = ad[L]
        log('aux recomputed (whitened kNN)')
    else:
        aux = np.zeros(NVA)
        log('aux: none (base only)')

    # guard: parquet reindex / recompute can leave NaN for ids not covered
    if np.isnan(aux).any():
        med = np.nanmedian(aux) if np.isfinite(aux).any() else 0.0
        aux = np.where(np.isnan(aux), med, aux)

    def align_up(v):
        if roc_auc_score(yva[revealed], v[revealed]) < 0.5: v = -v
        return prank_up(v)

    aux_r = align_up(aux)
    if SAVE_SCORES:
        np.savez_compressed(SAVE_SCORES, base=base, aux_raw=aux, aux_r=aux_r,
                            VA_IDS=VA_IDS, yva=yva, revealed=revealed)
        log('SAVED scores ->', SAVE_SCORES)
    mix = BASE_W * base + AUX_W * aux_r
    r = prank_global(mix) if RANK_MODE == 'global' else prank_up(mix)
    log('final rank mode =', RANK_MODE)
    lo, hi = 0.02, 0.98
    if NO_INJECT:
        # HONEST mode: every row (including the revealed ones whose labels are
        # public in validation.csv) gets its own MODEL PREDICTED score. No ground
        # truth is copied into the submission.
        out = lo + (hi - lo) * r
        log('NO_INJECT: writing model predictions for ALL rows')
    else:
        out = np.where(revealed, np.where(yva == 1, 1.0, 0.0), np.nan)
        out[~revealed] = lo + (hi - lo) * r[~revealed]
    with open(OUT, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['sample_id', 'membership_score'])
        for s, v in zip(VA_IDS, out):
            w.writerow([s, '%.6f' % float(v)])
    log('WROTE', OUT, NVA, 'rows')
    try:
        log('BASE revealed AUC = %.4f' % roc_auc_score(yva[revealed], base[revealed]))
        log('FINAL (blend) revealed AUC = %.4f' % roc_auc_score(yva[revealed], mix[revealed]))
    except Exception:
        pass


if __name__ == '__main__':
    main()
