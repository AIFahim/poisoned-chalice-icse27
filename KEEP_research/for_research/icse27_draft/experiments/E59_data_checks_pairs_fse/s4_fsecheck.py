"""Can the FSE-2026 archive serve as an unlabelled distillation pool? Size per language, and exact-content
overlap with train.csv / validation.csv (any overlap would leak).
Usage: python src/s4_fsecheck.py <fse parquet> <data dir>
"""
import sys, hashlib, pandas as pd
f = pd.read_parquet(sys.argv[1]); D = sys.argv[2]
h = lambda c: hashlib.md5(str(c).strip().encode("utf-8", "ignore")).hexdigest()
print("FSE rows", len(f), "columns", list(f.columns)); print(f.groupby(["split", "lang"]).size().unstack(0) if "split" in f else f.lang.value_counts())
fh = set(f.content.map(h))
for n in ("train", "validation"):
    d = pd.read_csv(f"{D}/{n}.csv"); dh = d.content.map(h)
    print(f"{n}: {len(d)} rows, exact content also in FSE: {dh.isin(fh).sum()}")
