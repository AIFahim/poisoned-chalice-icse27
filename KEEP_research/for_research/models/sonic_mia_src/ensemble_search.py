"""Ensemble search over attack components, scored by a local proxy of S_final = 1/2(AUC + novelty).

Key point about this competition's metric: novelty weights each caught member by
w_i = 1 - k_i/N, where k_i counts how many REFERENCE attacks (loss / Min-K% family)
also catch it at 1% FPR. So loss-like signal is not merely unhelpful -- correlating
with it actively destroys the novelty term. That motivates two things this search does
that a plain weight sweep cannot:
  1. it scores candidates on proxy S_final (both halves), not just AUC;
  2. it allows NEGATIVE weight on reference attacks, explicitly pushing our top-1%
     away from what the reference attacks already catch.
Proxy novelty is noisy (1% FPR on ~1250 negatives = ~12 samples), so every candidate is
also split-half validated: weights fit on half the labeled rows, scored on the other half.
"""
import numpy as np, pandas as pd, itertools, os
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
H="/home/people/25275311/mia/"; S="/scratch/25275311/"
rng=np.random.RandomState(0)

ref=pd.read_csv(H+"scores_submit_15b.csv",usecols=["sample_id","membership","neg_loss","mink20","mink20pp"])
r7=pd.read_csv(H+"scores_submit_7b.csv",usecols=["sample_id","neg_loss","mink20"]).rename(columns={"neg_loss":"nl7","mink20":"mk7"})
r3=pd.read_csv(H+"scores_submit_all.csv",usecols=["sample_id","neg_loss","mink20","mink20pp"]).rename(columns={"neg_loss":"nl3","mink20":"mk3","mink20pp":"pp3"})
base=ref.rename(columns={"neg_loss":"nl15","mink20":"mk15","mink20pp":"pp15"}).merge(r7,on="sample_id").merge(r3,on="sample_id")
ids=base["sample_id"].values
lab=base["membership"].notna().values
y=(base.loc[lab,"membership"]=="member").astype(int).values
print("rows",len(base),"labeled",lab.sum(),"member-rate %.3f"%y.mean(),flush=True)

def rk(x):
    x=np.asarray(x,float); x=np.nan_to_num(x,nan=np.nanmin(x[~np.isnan(x)]))
    return rankdata(x)/len(x)

REF_COLS=["nl15","mk15","pp15","nl7","mk7","nl3","mk3","pp3"]
REF={c:rk(base[c].values) for c in REF_COLS}

def load(fn):
    d=pd.read_csv(H+fn).set_index("sample_id")["membership_score"]
    return rk(d.reindex(ids).values)

# LEAKAGE: the novelty probe was TRAINED on the 2,500 labeled validation rows, so it scores
# AUC=1.0 on them. It must be excluded from any local objective; its weight is LB-tuned only.
COMP={}
for name,fn in [("clf","sub_finetune.csv"),("p49k","sub_full_pure.csv"),
                ("ftp500","sub_ftprobe_pure.csv"),("p20k","sub_gpuprobe.csv")]:
    if os.path.exists(H+fn): COMP[name]=load(fn)
NOV=load("sub_probe_probe.csv")   # leaky on labeled rows -- never enters the search
if os.path.exists(H+"sub_ft2_pure.csv"): COMP["ft2"]=load("sub_ft2_pure.csv")
# reference-attack signal, available to the search with a possibly NEGATIVE weight
COMP["refmix"]=rk(REF["nl15"]+REF["mk15"]+REF["pp15"])
COMP["xdiff"]=rk(base["nl15"].values-base["nl3"].values)   # cross-scale diff (orthogonal-ish)
print("components:",list(COMP),flush=True)

# ---- novelty weights from the reference attacks, computed on a given labeled subset ----
def caught(sc,yy):
    thr=np.quantile(sc[yy==0],0.99)
    return (sc>thr)&(yy==1)
def make_w(mask):
    yy=y[mask]; k=np.zeros(mask.sum())
    for c in REF_COLS: k+=caught(REF[c][lab][mask],yy).astype(int)
    return 1-k/len(REF_COLS), yy
def score(vec,mask,w,yy):
    sc=vec[lab][mask]
    auc=roc_auc_score(yy,sc)
    c=caught(sc,yy); nov=w[c].sum()/w[yy==1].sum()
    return auc,nov,0.5*(auc+nov)

allmask=np.ones(lab.sum(),bool)
w_all,y_all=make_w(allmask)
half=rng.permutation(lab.sum()); A=np.zeros(lab.sum(),bool); A[half[:lab.sum()//2]]=True; B=~A
w_A,y_A=make_w(A); w_B,y_B=make_w(B)

names=list(COMP); M=np.stack([COMP[n] for n in names])
def mix(wts): return rk(np.tensordot(np.asarray(wts,float),M,axes=1))

# ---- baselines ----
cur=load("sub_clf_addbest39.csv") if os.path.exists(H+"sub_clf_addbest39.csv") else None
print("\n%-34s %6s %7s %7s | %s"%("candidate","AUC","novelty","S_prox","split-half B"),flush=True)
def report(tag,vec):
    a,n,s=score(vec,allmask,w_all,y_all)
    ab,nb,sb=score(vec,B,w_B,y_B)
    print("%-34s %.4f %7.4f %7.4f | %.4f"%(tag,a,n,s,sb),flush=True)
    return s,sb
if cur is not None: report("CURRENT BEST (clf39, LB .65102)",cur)
report("w60 blend (LB .63496)", load("sub_full_w60.csv"))
for n in names: report("  component: "+n, COMP[n])
report("  [LEAKY] nov (trained on these rows)", NOV)

# ---- coordinate ascent on the A half, validated on B ----
GRID=np.array([-0.6,-0.4,-0.25,-0.15,-0.05,0,0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.7,1.0])
def search(mask,w,yy,restarts=12):
    best=(None,-1)
    for r in range(restarts):
        wts=np.zeros(len(names))
        wts[names.index("clf")]=1.0 if r==0 else rng.rand()
        if r>0:
            for j in range(len(names)): wts[j]=rng.choice(GRID)
            if np.abs(wts).sum()==0: wts[0]=1.0
        cs=score(mix(wts),mask,w,yy)[2]
        for _ in range(4):
            for j in range(len(names)):
                keep=wts[j]; bl,bs=keep,cs
                for g in GRID:
                    wts[j]=g
                    if np.abs(wts).sum()==0: continue
                    s=score(mix(wts),mask,w,yy)[2]
                    if s>bs: bs,bl=s,g
                wts[j]=bl; cs=bs
        if cs>best[1]: best=(wts.copy(),cs)
    return best
wA,sA=search(A,w_A,y_A)
print("\nfit on half A -> proxy S=%.4f"%sA,flush=True)
print("  weights:", {n:round(float(v),3) for n,v in zip(names,wA) if abs(v)>1e-9},flush=True)
vA=mix(wA); print("  held-out half B:", "%.4f"%score(vA,B,w_B,y_B)[2],flush=True)
wF,sF=search(allmask,w_all,y_all)
print("\nfit on ALL labeled -> proxy S=%.4f"%sF,flush=True)
print("  weights:", {n:round(float(v),3) for n,v in zip(names,wF) if abs(v)>1e-9},flush=True)

# ---- write candidates ----
out={}
# The searched mix is a leak-free AUC/novelty DRIVER. Blend it with the (leaky-locally but
# genuinely useful on the LB) novelty probe at several weights and let the LB choose.
drvA=mix(wA); drvF=mix(wF)
out["ens_driverA"]=drvA; out["ens_driverF"]=drvF
for a in (0.50,0.60,0.70,0.80):
    out["ens_dF_nov%d"%int(a*100)]=rk(a*drvF+(1-a)*NOV)
    out["ens_dA_nov%d"%int(a*100)]=rk(a*drvA+(1-a)*NOV)
# hand-built structured candidates around the known-good axis
b=load("sub_full_w60.csv")
for pen in (0.05,0.10,0.20):   # anti-reference penalty on top of the current best
    v=rk(0.39*COMP["clf"]+0.61*b-pen*COMP["refmix"]); out["ens_antiref%d"%int(pen*100)]=v
if "ft2" in COMP:
    for a,c in ((0.30,0.30),(0.25,0.35),(0.35,0.25)):
        out["ens_ft2_%d_%d"%(int(a*100),int(c*100))]=rk(a*COMP["ft2"]+c*COMP["clf"]+(1-a-c)*b)
print("\n%-34s %6s %7s %7s | %s"%("written candidate","AUC","novelty","S_prox","split-half B"),flush=True)
for k,v in out.items():
    report(k,v)
    pd.DataFrame({"sample_id":ids,"membership_score":v}).to_csv(H+"sub_%s.csv"%k,index=False)
print("\nENSEMBLE_SEARCH_DONE",flush=True)
