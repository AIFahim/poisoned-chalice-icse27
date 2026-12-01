"""Ali's dependency test: the pipeline must NOT work with the target removed.
Same GBM calibrator as s3_combo, fed (a) only the reference models' signals, (b) the target plus only
target-minus-reference DIFFERENCES with the reference's raw signals never given (the GBM can still rebuild
them from target - diff, so (c) also fits on differences alone), (d) the full s3_combo set for comparison.
"""
import sys, numpy as np
exec(open('src/s3_combo.py').read().split("R2 = [")[0])
R2 = [ref('mel4b'), ref('smol17')]
rich = [base, fam['hist'], fam['grad'], fam['ffn'], fsd]
run('(a) refs only: mel4b+smol17 raw', [(X['mel4b'][:, SIG], Xv['mel4b'][:, SIG]), (X['smol17'][:, SIG], Xv['smol17'][:, SIG])])
run('(a) refs only: 4 refs raw', [(X[r][:, SIG], Xv[r][:, SIG]) for r in ('mel4b', 'smol17', 'sc7b', 'smol3')])
run('(c) differences only (ref2)', R2)
run('(d) target rich + fsd, no refs', rich)
run('(d) full: rich + fsd + ref2', rich + R2)
