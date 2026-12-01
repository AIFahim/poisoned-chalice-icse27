"""Is there a model-free bias (shortcut) in the ICSE data, and how much of our honest validation score rides on it?

Members = files with exact duplicates in Stack v1 AND v2; non-members = files in neither. That construction
can leak non-memorisation cues (age of the code, licence headers, length, near-copies across splits).
This script measures them WITHOUT any LLM, trained on train.csv only and scored on the 2,500 revealed
validation rows:
  1. surface features (length, lines, years mentioned, licence/copyright, whitespace style) -> GBM
  2. bag of character n-grams -> logistic regression
  3. nearest train neighbour (word TF-IDF cosine): how often its label matches, by similarity
Then it scores our best ensemble on "unbiased" slices: rows the shortcut models cannot separate, rows far
from any train file, and the AUC computed within bins of the shortcut score.
"""
import sys, re, glob, os, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

DATA, D = sys.argv[1], sys.argv[2]
tr = pd.read_csv(f"{DATA}/train.csv").dropna(subset=["membership"]); tr["content"] = tr.content.fillna("")
v = pd.read_csv(f"{DATA}/validation.csv"); v["content"] = v.content.fillna("")
L = v.membership.notna().values; y = (v.membership[L] == "member").values.astype(int)
ytr = (tr.membership == "member").values.astype(int)
lang_tr = tr.sample_id.str.split("-").str[0].values; lang = v.sample_id.str.split("-").str[0].values
R = pd.read_csv(f"{D}/scores_attacks_full.csv")[["neg_loss", "mink20", "mink20pp", "zlib"]].values[L]
K = sum((R[:, j] > np.quantile(R[y == 0, j], 0.99)) for j in range(4))
YR = re.compile(r"\b(19[89]\d|20[0-2]\d)\b")


def met(s, yy=y, kk=K):
    a = roc_auc_score(yy, s); thr = np.quantile(s[yy == 0], 0.99); h = (s > thr) & (yy == 1)
    n = ((1 - kk / 4) * h).sum() / yy.sum(); fp, tp, _ = roc_curve(yy, s)
    return f"AUC {a:.4f} TPR1 {tp[fp <= .01].max():.3f} S {(a + n) / 2:.4f}  (n={len(yy)}, members {yy.mean():.2f})"


def surface(df):
    c = df.content
    yrs = c.apply(lambda t: [int(x) for x in YR.findall(t[:3000])])
    f = pd.DataFrame({
        "len": np.log1p(c.str.len()), "lines": np.log1p(c.str.count("\n")),
        "avgline": c.str.len() / (c.str.count("\n") + 1), "nonascii": c.apply(lambda t: sum(ord(ch) > 127 for ch in t) / (len(t) + 1)),
        "tabs": c.str.count("\t") / (c.str.count("\n") + 1), "crlf": c.str.contains("\r\n").astype(int),
        "trail_nl": c.str.endswith("\n").astype(int), "blank": c.str.count("\n\n") / (c.str.count("\n") + 1),
        "copyright": c.str[:3000].str.contains("(?i)copyright").astype(int),
        "license": c.str[:3000].str.contains("(?i)license|spdx").astype(int),
        "yr_max": yrs.apply(lambda l: max(l) if l else np.nan), "yr_min": yrs.apply(lambda l: min(l) if l else np.nan),
        "has_yr": yrs.apply(bool).astype(int),
        "comment_frac": c.apply(lambda t: len(re.findall(r"(?m)^\s*(//|#|\*|/\*)", t)) / (t.count("\n") + 1)),
        "todo": c.str.contains("TODO|FIXME").astype(int),
        "lang": pd.Categorical(df.sample_id.str.split("-").str[0]).codes,
    })
    return f


print("=== 1. surface-feature shortcut (no LLM) ===")
Ftr, Fv = surface(tr), surface(v)
for col in ["yr_max", "len", "copyright", "license", "crlf", "tabs"]:
    a, b = Ftr[col][ytr == 1], Ftr[col][ytr == 0]
    print(f"   train {col:10s} member mean {np.nanmean(a):8.3f}  non-member {np.nanmean(b):8.3f}")
yb = Ftr.yr_max.dropna().astype(int); lab = ytr[Ftr.yr_max.notna().values]
print("   train: member rate by max year mentioned:",
      {int(k): f"{g.mean():.2f}/{len(g)}" for k, g in pd.Series(lab, index=yb.values).groupby(level=0) if len(g) >= 100 and k >= 2010})
gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, categorical_features=[Ftr.columns.get_loc("lang")])
gb.fit(Ftr, ytr); s_surf = gb.predict_proba(Fv)[:, 1]
print("   surface GBM  ", met(s_surf[L]))

print("=== 2. character n-gram shortcut (no LLM) ===")
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=300000, sublinear_tf=True, min_df=3,
                      dtype=np.float32)
Xtr = vec.fit_transform(tr.content.str[:4000]); Xv = vec.transform(v.content.str[:4000])
lr = LogisticRegression(C=2.0, max_iter=3000); lr.fit(Xtr, ytr); s_ng = lr.decision_function(Xv)
print("   char-ngram LR", met(s_ng[L]))
coef = lr.coef_[0]; names = np.array(vec.get_feature_names_out())
print("   top member n-grams    :", [repr(x) for x in names[np.argsort(-coef)[:25]]])
print("   top non-member n-grams:", [repr(x) for x in names[np.argsort(coef)[:25]]])

print("=== 3. nearest train neighbour (word TF-IDF cosine) ===")
wv = TfidfVectorizer(token_pattern=r"[A-Za-z_][A-Za-z0-9_]{2,}", max_features=500000, sublinear_tf=True, dtype=np.float32)
Wtr = wv.fit_transform(tr.content); Wv = wv.transform(v.content)
nn_sim = np.zeros(len(v)); nn_lab = np.zeros(len(v), int)
for i in range(0, len(v), 500):
    S = (Wv[i:i + 500] @ Wtr.T).toarray(); j = S.argmax(1)
    nn_sim[i:i + 500] = S[np.arange(len(j)), j]; nn_lab[i:i + 500] = ytr[j]
simL, labL = nn_sim[L], nn_lab[L]
for lo, hi in [(0, .3), (.3, .5), (.5, .7), (.7, .9), (.9, .99), (.99, 1.01)]:
    m = (simL >= lo) & (simL < hi)
    if m.sum():
        print(f"   sim {lo:.2f}-{hi:.2f}: n={m.sum():5d}  member rate {y[m].mean():.2f}  NN label agrees {(labL[m] == y[m]).mean():.2f}")
print("   kNN-label as a score  ", met((nn_lab * nn_sim + (1 - nn_lab) * (1 - nn_sim))[L]))

print("=== 4. our best ensemble on bias-free slices ===")
def ln(s):
    o = np.zeros(len(s))
    for k in np.unique(lang):
        m = lang == k; o[m] = rankdata(s[m]) / m.sum()
    return o
C = {os.path.basename(f)[:-8]: ln(np.load(f).astype(float)) for f in glob.glob(f"{D}/*_val.npy")}
best = sum(C[c] for c in ["cl34_pre", "qw32_pre", "qw14_icse", "ds33_icse", "ds67_icse", "t_sc7b"])[L]
tgt = C["t_sc7b"][L]
short = rankdata(s_surf[L]) + rankdata(s_ng[L])                 # combined model-free shortcut score
print("   all revealed rows         best", met(best), "| target", met(tgt))
for name, m in [("no year mentioned", Fv.has_yr.values[L] == 0),
                ("NN sim < 0.5", simL < 0.5),
                ("NN sim < 0.3", simL < 0.3),
                ("shortcut-ambiguous (mid 50%)", (short > np.quantile(short, .25)) & (short < np.quantile(short, .75)))]:
    if m.sum() > 100 and 0 < y[m].mean() < 1:
        print(f"   {name:26s}", "best", met(best[m], y[m], K[m]), "| target", met(tgt[m], y[m], K[m]))
# AUC within shortcut-score deciles: how well do we rank members among files that LOOK the same to the shortcut?
bins = pd.qcut(short, 10, labels=False); aucs = []; w = []
for b in range(10):
    m = bins == b
    if 0 < y[m].mean() < 1:
        aucs.append(roc_auc_score(y[m], best[m])); w.append(m.sum())
print(f"   ensemble AUC within shortcut deciles (bias removed): {np.average(aucs, weights=w):.4f}  per decile {np.round(aucs, 3)}")
np.save(f"{D}/bias_scores.npy", np.c_[s_surf, s_ng, nn_sim, nn_lab])
