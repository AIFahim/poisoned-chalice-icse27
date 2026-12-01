"""Does validation.csv have pair / group structure (near-duplicate files, member vs non-member twins)?
Word TF-IDF nearest neighbour inside validation and inside train; label agreement of near-twins on the
revealed rows; per-language member rates. No model involved.
Usage: python src/s4_pairs.py <data dir>
"""
import sys, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
D = sys.argv[1]
v = pd.read_csv(f"{D}/validation.csv"); v["content"] = v.content.fillna("")
tr = pd.read_csv(f"{D}/train.csv").dropna(subset=["membership"]); tr["content"] = tr.content.fillna("")
v["lang"] = v.sample_id.str.split("-").str[0]; tr["lang"] = tr.sample_id.str.split("-").str[0]
print("validation langs:", v.lang.value_counts().to_dict())
print("train member rate by lang:", tr.groupby("lang").membership.apply(lambda s: round((s == "member").mean(), 3)).to_dict())
L = v.membership.notna()
print("revealed member rate by lang:", v[L].groupby("lang").membership.apply(lambda s: round((s == "member").mean(), 3)).to_dict())
for name, df in (("validation", v), ("train-20k", tr.sample(20000, random_state=0))):
    W = TfidfVectorizer(token_pattern=r"[A-Za-z_][A-Za-z0-9_]{2,}", max_features=300000, sublinear_tf=True, dtype=np.float32).fit_transform(df.content)
    sim = np.zeros(len(df)); nn = np.zeros(len(df), int)
    for i in range(0, len(df), 500):
        Sm = (W[i:i + 500] @ W.T).toarray()
        for r in range(Sm.shape[0]):
            Sm[r, i + r] = -1
        nn[i:i + 500] = Sm.argmax(1); sim[i:i + 500] = Sm.max(1)
    print(f"== {name}: nearest-neighbour similarity quantiles", np.round(np.quantile(sim, [.1, .25, .5, .75, .9, .99]), 3))
    lab = df.membership.values
    for lo in (0.5, 0.7, 0.9, 0.98):
        m = (sim >= lo) & pd.notna(lab) & pd.notna(lab[nn])
        if m.sum():
            same = (lab[m] == lab[nn][m]).mean()
            print(f"   sim >= {lo}: {m.sum()} labelled pairs, same label {same:.3f}, same lang {(df.lang.values[m] == df.lang.values[nn][m]).mean():.3f}")
