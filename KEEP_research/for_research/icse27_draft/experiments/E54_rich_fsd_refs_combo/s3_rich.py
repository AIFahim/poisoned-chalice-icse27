import sys, numpy as np, pandas as pd
sys.argv=['x',sys.argv[1],sys.argv[2],sys.argv[3]]
exec(open('src/s3_calib.py').read().split('print("== raw')[0])
from sklearn.ensemble import HistGradientBoostingClassifier
d=sys.argv[1]+'/rich_sc3b_'
fam={f:(np.load(d+f'train_{f}.npy').astype(np.float64),np.load(d+f'validation_{f}.npy').astype(np.float64)[L]) for f in ['hist','grad','ffn']}
base=(X['sc3b'][:,SIG],Xv['sc3b'][:,SIG])
def gb(A,Av):
    g=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,random_state=0).fit(A,ytr); return g.predict_proba(Av)[:,1]
for name,parts in [('scalars',[base]),('+hist',[base,fam['hist']]),('+grad',[base,fam['grad']]),('+ffn',[base,fam['ffn']]),
                   ('+hist+grad+ffn',[base,fam['hist'],fam['grad'],fam['ffn']]),('grad only',[fam['grad']]),('ffn only',[fam['ffn']])]:
    A=np.hstack([p[0] for p in parts]); Av=np.hstack([p[1] for p in parts])
    show(f'sc3b {name} LR',fit(A,Av)[0]); show(f'sc3b {name} GBM',gb(A,Av))
# with reference mel4b/smol differences
A=np.hstack([base[0],fam['hist'][0],fam['grad'][0],fam['ffn'][0],X['sc3b'][:,SIG]-X['mel4b'][:,SIG],X['sc3b'][:,SIG]-X['smol17'][:,SIG]])
Av=np.hstack([base[1],fam['hist'][1],fam['grad'][1],fam['ffn'][1],Xv['sc3b'][:,SIG]-Xv['mel4b'][:,SIG],Xv['sc3b'][:,SIG]-Xv['smol17'][:,SIG]])
show('sc3b all + ref(mel4b,smol17) LR',fit(A,Av)[0]); show('sc3b all + ref(mel4b,smol17) GBM',gb(A,Av))
