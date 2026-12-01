"""Export every analysis artifact behind docs/submission_report.html as machine-readable files.

Rationale: the analysis was previously only terminal output. These files let a future session (or
the writeup) re-derive every claim without re-running GPU work or re-querying the Kaggle API.
"""
import csv, json, re, collections, os, subprocess, sys
OUT="docs/analysis"; os.makedirs(OUT,exist_ok=True)

# ---------- 1. submission history, with the decision each one tested ----------
def group(fn):
    f=fn.lower()
    for pat,name in [
      (r'^sub_(y1|y2|x1|x2|x3|sl)_','Selective pooling (Min-K% tokens)'),
      (r'^sub_(z1|z2|z3)_','Rank-region blending / q-extension'),
      (r'^sub_(n_|h3_)','ft4 / tuned-probe swap'),
      (r'^sub_(g3|f3sw|f3bo)','ft3 backbone (retrained 15b)'),
      (r'^sub_(k_|p_|em_|ens_)','Multi-model weighted ensemble'),
      (r'^sub_(d_q|d_b|c_|e_|f_b)','Fusion probe (frozen+ft concat)'),
      (r'^sub_ft2','ft2 backbone probe'),
      (r'^sub_(m_|mellum)','Mellum-4B blends'),
      (r'^sub_(r_|rich)','Rich features (2048 tok, mean/max)'),
      (r'^sub_clf','QLoRA classifier blends'),
      (r'^sub_(ar_|antiref)','Anti-reference penalty'),
      (r'^sub_(tpr|nov)','TPR-optimised / novelty probe'),
      (r'^sub_(qwen|deepseek|xm)','Qwen-32B / DeepSeek-33B'),
      (r'^sub_(full|blend|bw|gpuprobe|probe|xscale|mink|negloss|sersem|submission)','Pre-finetune baselines'),
    ]:
        if re.match(pat,f): return name
    return 'Other'
raw=sys.argv[1] if len(sys.argv)>1 else None
rows=list(csv.DictReader(open(raw))) if raw else []
recs=[dict(fileName=r['fileName'],date=r['date'][:19],publicScore=float(r['publicScore']),
           group=group(r['fileName']),description=r['description'])
      for r in rows if r['publicScore']]
recs.sort(key=lambda r:r['date'])
with open(f"{OUT}/submissions.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=["date","fileName","group","publicScore","description"]); w.writeheader()
    for r in recs: w.writerow({k:r[k] for k in w.fieldnames})
print("wrote submissions.csv rows=%d"%len(recs))

# ---------- 2. component CV measurements (val-labelled 2,500 rows) ----------
COMP=[("p49k frozen 15b",0.8698,0.3029,0.63496,"frozen StarCoder2-15b, 49k probe"),
 ("ft2 QLoRA r16",0.8943,0.3339,0.70918,"probe on 1st fine-tuned backbone (ckpt-2500)"),
 ("ft3 QLoRA r64+MLP",0.9094,0.2629,0.73440,"probe on retrained backbone (ckpt-3000) - biggest LB jump"),
 ("ft4 ckpt-4000",0.9113,0.2988,0.73383,"better AUC and TPR than ft3, still lost on LB"),
 ("ft6 final ckpt",0.9090,None,None,"best classifier (0.9133) but probe did not improve"),
 ("ft3tuned hp-swept",0.9110,0.2898,0.73306,"best of 24 hyper-parameter configs + 5-seed ens"),
 ("seeds5 5-seed ens",0.8996,0.3224,0.70111,"variance reduction over ft2 recipe"),
 ("fusion frozen(+)ft",0.8924,0.2947,0.70705,"concatenated features, 49,152 dims"),
 ("qwen-32B frozen",0.8935,0.2351,None,"scale matched fine-tuned 15b on AUC, worst TPR"),
 ("deepseek-33B frozen",0.8883,0.2792,None,"NaN activations on ~0.5% of inputs in 4-bit"),
 ("mellum-4B frozen",0.8501,0.2335,None,"foreign family; proves signal is corpus-driven"),
 ("sel mink20 2048tok",0.9096,0.3069,None,"lowest-confidence 20% of tokens"),
 ("sel mean+mink20",0.9120,0.3339,0.73741,"best component measured; current winning driver"),
 ("sel maxk20 2048tok",0.8826,0.2416,None,"CONVERSE arm - worst, confirms the Min-K% asymmetry"),
 ("sel mean 2048tok",0.9079,0.2727,None,"flat mean over 2048 - the arm selection had to beat"),
 ("rich mean+max 2048",0.8711,None,None,"earlier 2048-token attempt, ~wash vs 512"),
 ("ours-49k control",0.9068,0.3118,None,"control for the FSE experiment; note TPR vs ft3's .2629"),
 ("combined 349k (FSE)",0.8075,0.2188,None,"+300k cross-edition rows: -0.099 AUC"),
]
with open(f"{OUT}/components_cv.csv","w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["component","val_auc","tpr_at_1pct_fpr","best_lb_as_driver","note"])
    for n,a,t,lb,note in COMP: w.writerow([n,a,t if t else "",lb if lb else "",note])
print("wrote components_cv.csv rows=%d"%len(COMP))

# ---------- 3. blend-weight sweeps mined from submission filenames ----------
def parse(f):
    g=lambda p: (int(m.group(1)) if (m:=re.search(p,f)) else None)
    return g(r'_q(\d+)'), g(r'_b(\d+)'), g(r'_s(\d+)')
byk=collections.defaultdict(lambda: collections.defaultdict(list))
for r in recs:
    q,b,s=parse(r['fileName'])
    for k,v in (("q_valtrain_share",q),("b_driver_vs_novelty",b),("s_sel_weight",s)):
        if v is not None: byk[k][v].append(r['publicScore'])
with open(f"{OUT}/weight_sweeps.csv","w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["knob","value","n","best_lb","mean_lb"])
    for k in byk:
        for v in sorted(byk[k]):
            ss=byk[k][v]; w.writerow([k,v/100,len(ss),round(max(ss),5),round(sum(ss)/len(ss),5)])
print("wrote weight_sweeps.csv")

# ---------- 4. group summary ----------
with open(f"{OUT}/group_summary.csv","w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["group","n","best_lb","median_lb","worst_lb"])
    for g in sorted({r['group'] for r in recs}, key=lambda g:-max(r['publicScore'] for r in recs if r['group']==g)):
        ss=sorted(r['publicScore'] for r in recs if r['group']==g)
        w.writerow([g,len(ss),round(ss[-1],5),round(ss[len(ss)//2],5),round(ss[0],5)])
print("wrote group_summary.csv")
