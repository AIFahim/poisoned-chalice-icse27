import pandas as pd, numpy as np, glob, sys
from sklearn.metrics import roc_auc_score, roc_curve
v=pd.read_csv('/home/people/25275311/mia/data/validation.csv'); v=v[v.membership.notna()]
v['y']=(v.membership=='member').astype(int); v['lang']=v.sample_id.str.split('-').str[0]
t=pd.read_csv('/home/people/25275311/mia/data/train.csv',usecols=['sample_id','membership'])
t['lang']=t.sample_id.str.split('-').str[0]
print('val labeled',len(v),'member rate',v.y.mean().round(3), v.groupby('lang').y.agg(['mean','size']).round(2).T.to_dict())
print('train member rate',(t.membership=='member').mean().round(3), t.groupby('lang').size().to_dict())
def tpr(y,s,f=0.01):
    fp,tp,_=roc_curve(y,s); return tp[fp<=f].max()
D='/home/people/25275311/mia/s2r/var/'
for n in ['h4_full_r128_3ep','h1_t4_len256','m_sc3b_B','m_sc3b_C','m_smol17_C','m_mel4b_B','m_sc3b_A' ]:
    f=glob.glob(D+n+'/sub_*.csv')
    if not f: continue
    p=pd.read_csv(f[0]); m=v.merge(p,on='sample_id')
    out=f"{n:20s} AUC {roc_auc_score(m.y,m.membership_score):.4f} TPR1 {tpr(m.y,m.membership_score):.3f} TPR5 {tpr(m.y,m.membership_score,.05):.3f} |"
    for l,g in m.groupby('lang'): out+=f" {l}:{roc_auc_score(g.y,g.membership_score):.3f}"
    print(out)
