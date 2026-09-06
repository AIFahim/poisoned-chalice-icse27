"""Blend the QLoRA fine-tune classifier's predictions (sub_finetune.csv) with our best."""
import numpy as np, pandas as pd, sys
from scipy.stats import rankdata
H="/home/people/25275311/mia/" if len(sys.argv)<2 else sys.argv[1]
clf=pd.read_csv(H+"sub_finetune.csv")
nov=pd.read_csv(H+"sub_probe_probe.csv").set_index("sample_id")["membership_score"]
bst=pd.read_csv(H+"sub_full_w60.csv").set_index("sample_id")["membership_score"]
pure=pd.read_csv(H+"sub_full_pure.csv").set_index("sample_id")["membership_score"]
m=(clf.rename(columns={"membership_score":"clf"})
     .merge(nov.rename("nov"),left_on="sample_id",right_index=True)
     .merge(bst.rename("best"),left_on="sample_id",right_index=True)
     .merge(pure.rename("pure"),left_on="sample_id",right_index=True))
print("rows",len(m),flush=True)
rc=rankdata(m["clf"]); rnov=rankdata(m["nov"]); rbest=rankdata(m["best"]); rpure=rankdata(m["pure"])
print("corr(clf,best)=%.3f corr(clf,nov)=%.3f corr(clf,pure)=%.3f"%(
    np.corrcoef(rc,rbest)[0,1], np.corrcoef(rc,rnov)[0,1], np.corrcoef(rc,rpure)[0,1]),flush=True)
def w(fn,arr): m[["sample_id"]].assign(membership_score=np.asarray(arr,float)).to_csv(H+fn,index=False)
w("sub_clf_pure.csv", m["clf"].values)
for a in (0.10,0.15,0.20,0.30,0.40):
    w("sub_clf_addbest%d.csv"%int(a*100), a*rc+(1-a)*rbest)
for a in (0.50,0.60,0.70):
    w("sub_clf_nov%d.csv"%int(a*100), a*rc+(1-a)*rnov)
for a,b in ((0.25,0.35),(0.35,0.30)):
    w("sub_clf_tri%d_%d.csv"%(int(a*100),int(b*100)), a*rc+b*rpure+(1-a-b)*rnov)
print("CLFBLEND_DONE",flush=True)
