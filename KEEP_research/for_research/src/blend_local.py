"""Stdlib rank-blend of submission CSVs (no numpy/pandas needed)."""
import csv, sys
def load(f):
    return {r["sample_id"]: float(r["membership_score"]) for r in csv.DictReader(open(f))}
def ranks(d, ids):
    order=sorted(ids, key=lambda i: d[i])
    out={}; i=0
    while i<len(order):
        j=i
        while j+1<len(order) and d[order[j+1]]==d[order[i]]: j+=1
        avg=(i+j)/2.0+1
        for k in range(i,j+1): out[order[k]]=avg
        i=j+1
    return out
clf=load("sub_finetune.csv"); best=load("sub_full_w60.csv")
nov=load("sub_probe_probe.csv"); pure=load("sub_full_pure.csv")
ids=sorted(set(clf) & set(best) & set(nov) & set(pure))
assert len(ids)==5000, len(ids)
rc,rb,rn,rp = ranks(clf,ids), ranks(best,ids), ranks(nov,ids), ranks(pure,ids)
def write(fn, fn_score):
    with open(fn,"w",newline="") as fh:
        w=csv.writer(fh); w.writerow(["sample_id","membership_score"])
        for i in ids: w.writerow([i, fn_score(i)])
    print("wrote",fn)
for a in (45,50,55,60,65,70,80,90):
    x=a/100.0
    write("sub_clf_addbest%d.csv"%a, lambda i,x=x: x*rc[i]+(1-x)*rb[i])
# 3-way with heavier clf, since clf weight is the thing that is helping
for a,b in ((0.40,0.30),(0.45,0.25),(0.50,0.25),(0.55,0.20),(0.60,0.20)):
    write("sub_clf_tri%d_%d.csv"%(int(a*100),int(b*100)),
          lambda i,a=a,b=b: a*rc[i]+b*rp[i]+(1-a-b)*rn[i])
