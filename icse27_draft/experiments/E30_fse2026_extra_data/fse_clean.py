import pandas as pd, glob, hashlib, re
R='/scratch/25275311/hf/hub/datasets--Poisoned-Chalice--FSE-2026/snapshots/52e91c3351e094fd1a65ed542bd562add5a31810/'
df=pd.concat([pd.read_parquet(f).assign(lang=f.split('/')[-2].lower(), split=f.split('/')[-1].split('-')[0]) for f in sorted(glob.glob(R+'*/*.parquet'))])
df=df[df.content.notna()]; df['y']=(df.membership=='member').astype(int)
pass
H=lambda s: hashlib.md5(s.encode('utf-8','ignore')).hexdigest()
N=lambda s: hashlib.md5(re.sub(r'\s+','',s).encode('utf-8','ignore')).hexdigest()
for d in [df]: d['h']=d.content.map(H); d['hn']=d.content.map(N)
v=pd.read_csv('/home/people/25275311/mia/data/validation.csv'); t=pd.read_csv('/home/people/25275311/mia/data/train.csv'); v=v[v.content.notna()]; t=t[t.content.notna()]
for d in [v,t]: d['h']=d.content.map(H); d['hn']=d.content.map(N)
print('FSE dup within',df.hn.duplicated().sum())
bad=set(v.hn)
tl=dict(zip(t.hn,t.membership))
ov=df[df.hn.isin(tl)]; print('overlap with ICSE train',len(ov),'label agree',(ov.membership==ov.hn.map(tl)).mean())
vl=v.dropna(subset=['membership']); vl=dict(zip(vl.hn,vl.membership)); ov=df[df.hn.isin(vl)]
print('overlap with ICSE val (labeled)',len(ov),'agree',(ov.membership==ov.hn.map(vl)).mean(), 'overlap any val',df.hn.isin(bad).sum())
c=df[~df.hn.isin(bad) & ~df.hn.isin(tl)].drop_duplicates('hn')
print('clean',len(c), c.groupby('lang').y.agg(['mean','size']).to_dict())
c[['content','membership','lang','split','hn']].to_parquet('/scratch/25275311/s2r/fse_clean.parquet')
