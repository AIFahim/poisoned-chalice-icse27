"""s3_rich's best set (sc3b scalars + hist + grad + ffn + reference differences) plus FSD deltas.
FSD fine-tuned the target on 2,000 train.csv non-members (fsd_sc3b_fsd_used.npy); those rows are dropped
from calibrator fitting, since their post-fine-tuning loss is not a fair signal.
"""
import sys, numpy as np, pandas as pd
exec(open('src/s3_calib.py').read().split('print("== raw')[0])
from sklearn.ensemble import HistGradientBoostingClassifier
d = F + '/rich_sc3b_'
fam = {f: (np.load(d + f'train_{f}.npy').astype(np.float64), np.load(d + f'validation_{f}.npy').astype(np.float64)[L])
       for f in ['hist', 'grad', 'ffn']}
fsd = (np.load(F + '/fsd_sc3b_train_fsd.npy').astype(np.float64), np.load(F + '/fsd_sc3b_validation_fsd.npy').astype(np.float64)[L])
keep = np.ones(len(ytr), bool); keep[np.load(F + '/fsd_sc3b_fsd_used.npy')] = False
ref = lambda r: (X['sc3b'][:, SIG] - X[r][:, SIG], Xv['sc3b'][:, SIG] - Xv[r][:, SIG])
base = (X['sc3b'][:, SIG], Xv['sc3b'][:, SIG])


def run(tag, parts, seeds=(0, 1, 2)):
    A = np.hstack([p[0] for p in parts])[keep]; Av = np.hstack([p[1] for p in parts]); yk = ytr[keep]
    p = np.mean([HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, random_state=s)
                 .fit(A, yk).predict_proba(Av)[:, 1] for s in seeds], 0)
    return show(tag, p)


R2 = [ref('mel4b'), ref('smol17')]
R4 = R2 + [ref('sc7b'), ref('smol3')]
run('fsd only', [fsd])
run('scalars + fsd', [base, fsd])
run('all (no fsd) + ref2', [base, fam['hist'], fam['grad'], fam['ffn']] + R2)
run('all + fsd + ref2', [base, fam['hist'], fam['grad'], fam['ffn'], fsd] + R2)
run('all + fsd + ref4', [base, fam['hist'], fam['grad'], fam['ffn'], fsd] + R4)
run('all + fsd (no ref)', [base, fam['hist'], fam['grad'], fam['ffn'], fsd])
