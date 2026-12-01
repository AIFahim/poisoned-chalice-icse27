import pandas as pd, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
v=pd.read_csv('/home/people/25275311/mia/data/validation.csv'); v['content']=v.content.fillna('')
v['lang']=v.sample_id.str.split('-').str[0]
for lang,g in v.groupby('lang'):
    X=TfidfVectorizer(analyzer='char_wb',ngram_range=(4,4),max_features=200000,sublinear_tf=True).fit_transform(g.content)
    nn=NearestNeighbors(n_neighbors=2,metric='cosine').fit(X); d,i=nn.kneighbors(X)
    sim=1-d[:,1]; j=i[:,1]; m=g.membership.values
    both=pd.notna(m)&pd.notna(m[j])
    out=f'{lang}: sim quantiles {np.round(np.quantile(sim,[.1,.5,.9,.99]),3)}'
    for lo in [0.5,0.8,0.95]:
        s=both&(sim>lo); 
        if s.sum(): out+=f' | sim>{lo}: n={s.sum()} same-label {np.mean(m[s]==m[j][s]):.2f}'
    print(out, flush=True)
# mutual NN pair count overall
