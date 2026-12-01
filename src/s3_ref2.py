"""Are the big non-Stack code models clean references? (frozen-LM signals from run_refx.sh / s2_extract)
For each: (a) its own signals only, no target -> must stay near the no-model floor (dependency test);
(b) target sc3b rich + FSD + (target - ref) differences -> should beat the no-reference 0.379.
Fitted on the 20k train subset the references were extracted on (minus FSD fine-tuning rows).
Usage: python src/s3_ref2.py <s2r dir> <data dir> <scores_attacks_full.csv> <s3ref dir>
"""
import sys, numpy as np, pandas as pd
G = sys.argv[4]; sys.argv = sys.argv[:4]
exec(open('src/s3_combo.py').read().split("R2 = [")[0])
ids = pd.read_csv(f'{F}/starcoder2-3b_train_meta.csv').sample_id.values
sub = pd.read_csv(f'{G}/cl34_train_s20k_meta.csv').sample_id.values
pos = pd.Series(np.arange(len(ids)), index=ids)[sub].values
keep_full = keep.copy(); m = keep_full[pos]                    # FSD rows dropped
REFS = ['cl34', 'qw32', 'ds33', 'qw14', 'ds67']
RX = {r: (np.load(f'{G}/{r}_train_s20k_scalars.npy').astype(np.float64)[:, SIG], np.load(f'{G}/{r}_validation_scalars.npy').astype(np.float64)[L][:, SIG]) for r in REFS}
yS = ytr[pos][m]


def run2(tag, parts, seeds=(0, 1, 2)):
    A = np.hstack([p[0] for p in parts])[m]; Av = np.hstack([p[1] for p in parts])
    p = np.mean([HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, random_state=s)
                 .fit(A, yS).predict_proba(Av)[:, 1] for s in seeds], 0)
    return show(tag, p)


T = lambda p: (p[0][pos], p[1])                                  # target feature rows on the subset
rich = [T(base), T(fam['hist']), T(fam['grad']), T(fam['ffn']), T(fsd)]
d = lambda r: (X['sc3b'][pos][:, SIG] - RX[r][0], Xv['sc3b'][:, SIG] - RX[r][1])
#run2('target rich + fsd, no ref (20k)', rich)
for r in []:
    run2(f'(a) {r} alone, no target', [RX[r]])
    run2(f'(b) target + diff {r}', rich + [d(r)])
#run2('(a) all 5 refs, no target', [RX[r] for r in REFS])
#run2('(b) target + diff all 5', rich + [d(r) for r in REFS])
# the clean pair (alone near the no-model floor): DeepSeek-Coder 33b + 6.7b
run2('(a) ds33+ds67, no target', [RX['ds33'], RX['ds67']])
run2('(b) target + diff ds33 + ds67', rich + [d('ds33'), d('ds67')])
