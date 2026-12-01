import hashlib, glob, pandas as pd, pyarrow.parquet as pq
h=lambda s: hashlib.sha256(s.encode('utf-8','ignore')).hexdigest()
tr=pd.read_csv('/home/people/25275311/mia/data/train.csv'); va=pd.read_csv('/home/people/25275311/mia/data/validation.csv')
ic={h(c):('train',m) for c,m in zip(tr.content,tr.membership)}; iv={h(c):('val',m) for c,m in zip(va.content,va.membership)}
files=sorted(glob.glob('/scratch/25275311/hf/hub/datasets--Poisoned-Chalice--FSE-2026/snapshots/*/**/*.parquet',recursive=True))
print(len(files),'parquet files')
n=0; hit_tr=0; hit_va=0; agree=0; tot=0
for f in files:
    t=pq.read_table(f).to_pandas()
    col='content' if 'content' in t else t.columns[0]
    for c,m in zip(t[col], t.get('membership', [None]*len(t))):
        k=h(str(c)); n+=1
        if k in ic: hit_tr+=1
        if k in iv:
            hit_va+=1
            if iv[k][1]==iv[k][1] and m is not None: tot+=1; agree+= (str(iv[k][1])==str(m))
print('FSE rows',n,'overlap with ICSE train',hit_tr,'with ICSE val',hit_va,'label-agree (val, labeled)',agree,'/',tot)
