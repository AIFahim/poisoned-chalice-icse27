"""Weighted multi-model ensemble search, scored on a LEAK-FREE local proxy.

Objective: 1/2(AUC + TPR@1%FPR) on the 2,500 labeled validation rows. This approximates the real
metric because S_novelty collapses to ~TPR@1%FPR here (97% of members are caught by no reference
attack, so w_i ~ 1). Only components trained on train.csv are scored -- the 2.5k "novelty" probe
is excluded because it was TRAINED on these rows and reads AUC 1.000 (that leak is what made every
earlier local estimate useless). Its weight stays LB-tuned.

Split-half validation is included because a previous coordinate-ascent search scored 0.6648
in-sample and 0.5802 held-out, i.e. it overfit and the LB then confirmed the overfit.
"""
import csv, itertools, random, sys
csv.field_size_limit(sys.maxsize)   # validation.csv holds whole source files in one field
def load(f):
    return {r["sample_id"]: float(r["membership_score"]) for r in csv.DictReader(open(f))}
def ranks(d, ids):
    o=sorted(ids,key=lambda i:d[i]); out={}; i=0
    while i<len(o):
        j=i
        while j+1<len(o) and d[o[j+1]]==d[o[i]]: j+=1
        a=(i+j)/2.0+1
        for k in range(i,j+1): out[o[k]]=a/len(ids)
        i=j+1
    return out
def auc(scores, y):
    pairs=sorted(zip(scores,y)); n1=sum(y); n0=len(y)-n1
    r=0.0; i=0
    while i<len(pairs):
        j=i
        while j+1<len(pairs) and pairs[j+1][0]==pairs[i][0]: j+=1
        avg=(i+j)/2.0+1
        for k in range(i,j+1):
            if pairs[k][1]==1: r+=avg
        i=j+1
    return (r-n1*(n1+1)/2)/(n1*n0)
def tpr_at(scores, y, fpr=0.01):
    neg=sorted([s for s,l in zip(scores,y) if l==0], reverse=True)
    k=max(1,int(len(neg)*fpr)); thr=neg[k-1]
    pos=[s for s,l in zip(scores,y) if l==1]
    return sum(1 for s in pos if s>thr)/len(pos)
def proxy(scores,y): return 0.5*(auc(scores,y)+tpr_at(scores,y))

lab={}
for r in csv.DictReader(open("data/validation.csv")):
    m=r.get("membership","")
    if m in ("member","nonmember","non-member"): lab[r["sample_id"]]= 1 if m=="member" else 0
# LEAK-FREE ONLY: every component here is trained on train.csv alone. Excluded:
#   nov      (sub_probe_probe.csv) - trained on the 2,500 labeled val rows, reads AUC 1.000
#   valtrain (sub_valtrain.csv)    - trained on train.csv PLUS those same rows, reads AUC 0.973
# Both are legitimate submission components; they just cannot be scored on these rows.
COMPS={"ft2":"sub_ft2_pure.csv","fusion":"sub_fus_pure.csv","qwen":"sub_qwen_pure.csv",
       "mellum":"sub_mellum_pure.csv","p49k":"sub_full_pure.csv","seeds5":"sub_seeds5.csv",
       "deepseek":"sub_deepseek_pure.csv","ft3":"sub_ft3_pure.csv"}
raw={n:load(f) for n,f in COMPS.items()}
ids=sorted(set.intersection(*[set(d) for d in raw.values()]))
R={n:ranks(d,ids) for n,d in raw.items()}
lids=[i for i in ids if i in lab]; y=[lab[i] for i in lids]
print("labeled rows",len(lids),"components",list(R))
names=list(R)
def mix(w, subset):
    return [sum(w[k]*R[n][i] for k,n in enumerate(subset)) for i in lids]
print("\n%-12s %7s %9s %8s"%("component","AUC","TPR@1%","proxy"))
for n in names:
    s=[R[n][i] for i in lids]; print("%-12s %7.4f %9.4f %8.4f"%(n,auc(s,y),tpr_at(s,y),proxy(s,y)))

rnd=random.Random(0)
half=list(range(len(lids))); rnd.shuffle(half)
A=set(half[:len(half)//2]); B=set(half[len(half)//2:])
def sub_eval(scores, idxs):
    ss=[scores[i] for i in sorted(idxs)]; yy=[y[i] for i in sorted(idxs)]
    return proxy(ss,yy)
GRID=[0,0.1,0.2,0.3,0.5,0.7,1.0]
best=(None,None,-1)
subset=names
for restart in range(8):
    w=[rnd.choice(GRID) for _ in subset]
    if sum(w)==0: w[0]=1.0
    cur=sub_eval(mix(w,subset),A)
    for _ in range(3):
        for k in range(len(subset)):
            keep,bs=w[k],cur
            for g in GRID:
                w[k]=g
                if sum(w)==0: continue
                s=sub_eval(mix(w,subset),A)
                if s>bs: bs,keep=s,g
            w[k]=keep; cur=bs
    hb=sub_eval(mix(w,subset),B)
    if hb>best[2]: best=(list(w),cur,hb)
w,fitA,heldB=best
print("\nbest weights (fit on half A):", {n:round(v,2) for n,v in zip(subset,w) if v>0})
print("  fit-half A proxy %.4f | HELD-OUT half B proxy %.4f"%(fitA,heldB))
sft2=[R["ft2"][i] for i in lids]
print("  reference: ft2 alone  A %.4f | B %.4f"%(sub_eval(sft2,A),sub_eval(sft2,B)))
# write the ensemble over ALL rows for submission
tot=sum(w)
out=[(i,sum(wk*R[n][i] for wk,n in zip(w,subset))/tot) for i in ids]
with open("sub_ens_multi.csv","w",newline="") as fh:
    wr=csv.writer(fh); wr.writerow(["sample_id","membership_score"])
    for i,v in out: wr.writerow([i,v])
print("wrote sub_ens_multi.csv")
