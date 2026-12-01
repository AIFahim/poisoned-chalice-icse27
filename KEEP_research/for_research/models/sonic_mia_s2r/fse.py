import pandas as pd, glob, hashlib
R='/scratch/25275311/hf/hub/datasets--Poisoned-Chalice--FSE-2026/snapshots/52e91c3351e094fd1a65ed542bd562add5a31810/'
print(open(R+'README.md').read()[:3000])
fs=sorted(glob.glob(R+'*/*.parquet')); df=[]
for f in fs:
    d=pd.read_parquet(f); d['lang']=f.split('/')[-2]; d['split']=f.split('/')[-1].split('-')[0]; df.append(d)
df=pd.concat(df); print(df.columns.tolist(), len(df)); print(df.drop(columns=[c for c in df.columns if df[c].dtype==object and df[c].astype(str).str.len().mean()>200]).head())
lab=[c for c in df.columns if 'member' in c.lower() or 'label' in c.lower()]; print('label cols',lab)
for c in lab: print(df.groupby(['lang','split'])[c].agg(['mean','size']))
