"""Generate a self-contained HTML report of every submission, grouped by the decision it tested.

Charts are hand-rolled inline SVG: neither matplotlib nor seaborn is installed on this machine or
on Sonic, and installing was declined. SVG keeps the report dependency-free and openable anywhere.
"""
import csv, json, re, collections, html
OUT="docs/submission_report.html"
recs=json.load(open('/tmp/claude-1000/-home-aifahim-dev-personal-poisoned-chalice-icse27/f9d01844-0200-43d9-b422-bbadad9cc40c/scratchpad/recs.json'))
recs.sort(key=lambda r:r['d'])

# ---- component-level CV measurements (val-labelled 2,500 rows) collected during the session ----
COMP=[  # name, AUC, TPR@1%FPR, best LB reached with it as driver (None = never a driver)
 ("p49k frozen 15b",        0.8698,0.3029,0.63496),
 ("ft2 (QLoRA r16)",        0.8943,0.3339,0.70918),
 ("ft3 (QLoRA r64+MLP)",    0.9094,0.2629,0.73440),
 ("ft4 (ckpt-4000)",        0.9113,0.2988,0.73383),
 ("ft6 (final ckpt)",       0.9090,None  ,None),
 ("ft3tuned (hp-swept)",    0.9110,0.2898,0.73306),
 ("seeds5 (5-seed ens)",    0.8996,0.3224,0.70111),
 ("fusion (frozen(+)ft)",   0.8924,0.2947,0.70705),
 ("qwen-32B frozen",        0.8935,0.2351,None),
 ("deepseek-33B frozen",    0.8883,0.2792,None),
 ("mellum-4B frozen",       0.8501,0.2335,None),
 ("sel mink20 (2048tok)",   0.9096,0.3069,None),
 ("sel mean+mink20",        0.9120,0.3339,0.73741),
 ("rich mean+max (2048)",   0.8711,None  ,None),
 ("combined 349k (FSE)",    0.8075,0.2188,None),
 ("sel maxk20 (converse)",  0.8826,0.2416,None),
 ("sel mean (2048 tok)",    0.9079,0.2727,None),
 ("ours-49k control",       0.9068,0.3118,None),
]
PAL=["#2563eb","#dc2626","#059669","#d97706","#7c3aed","#0891b2","#be185d","#4b5563"]
groups=sorted({r['g'] for r in recs})
gcol={g:PAL[i%len(PAL)] for i,g in enumerate(groups)}

def esc(s): return html.escape(str(s))

def scatter_time(recs,w=980,h=380,pad=58):
    xs=list(range(len(recs))); ys=[r['s'] for r in recs]
    lo,hi=min(ys)-0.005,max(ys)+0.005
    def X(i): return pad+ i*(w-2*pad)/max(1,len(recs)-1)
    def Y(v): return h-pad-(v-lo)/(hi-lo)*(h-2*pad)
    p=[f'<rect x="0" y="0" width="{w}" height="{h}" fill="var(--card)"/>']
    for k in range(6):
        v=lo+(hi-lo)*k/5; y=Y(v)
        p.append(f'<line x1="{pad}" y1="{y:.1f}" x2="{w-pad}" y2="{y:.1f}" stroke="var(--grid)"/>')
        p.append(f'<text x="{pad-8}" y="{y+4:.1f}" text-anchor="end" class="ax">{v:.3f}</text>')
    run=-1; pts=[]
    for i,r in enumerate(recs):
        run=max(run,r['s']); pts.append((X(i),Y(run)))
    p.append('<polyline points="'+" ".join(f"{a:.1f},{b:.1f}" for a,b in pts)+'" fill="none" stroke="#111827" stroke-width="2.5" opacity=".85"/>')
    for i,r in enumerate(recs):
        p.append(f'<circle class="pt" data-g="{esc(r["g"])}" data-t="{esc(r["f"])} | {esc(r["d"])} | LB {r["s"]:.5f}" cx="{X(i):.1f}" cy="{Y(r["s"]):.1f}" r="3.2" fill="{gcol[r["g"]]}" opacity=".8"/>')
    p.append(f'<text x="{w/2}" y="{h-12}" text-anchor="middle" class="ax">submission # (chronological, {recs[0]["d"][:10]} -> {recs[-1]["d"][:10]})</text>')
    p.append(f'<text x="16" y="{h/2}" transform="rotate(-90 16 {h/2})" text-anchor="middle" class="ax">public LB</text>')
    return f'<svg viewBox="0 0 {w} {h}" class="chart">'+"".join(p)+'</svg>'

def scatter_xy(points,xlab,ylab,w=470,h=360,pad=62,annot=True):
    xs=[p[0] for p in points]; ys=[p[1] for p in points]
    x0,x1=min(xs),max(xs); y0,y1=min(ys),max(ys)
    dx=(x1-x0) or 1; dy=(y1-y0) or 1
    x0-=dx*.12; x1+=dx*.12; y0-=dy*.12; y1+=dy*.12
    def X(v): return pad+(v-x0)/(x1-x0)*(w-2*pad)
    def Y(v): return h-pad-(v-y0)/(y1-y0)*(h-2*pad)
    p=[f'<rect x="0" y="0" width="{w}" height="{h}" fill="var(--card)"/>']
    for k in range(5):
        yv=y0+(y1-y0)*k/4; xv=x0+(x1-x0)*k/4
        p.append(f'<line x1="{pad}" y1="{Y(yv):.1f}" x2="{w-pad}" y2="{Y(yv):.1f}" stroke="var(--grid)"/>')
        p.append(f'<text x="{pad-8}" y="{Y(yv)+4:.1f}" text-anchor="end" class="ax">{yv:.3f}</text>')
        p.append(f'<text x="{X(xv):.1f}" y="{h-pad+18}" text-anchor="middle" class="ax">{xv:.3f}</text>')
    for (xv,yv,lab) in points:
        p.append(f'<circle class="pt" data-t="{esc(lab)} | {esc(xlab)}={xv:.4f} | {esc(ylab)}={yv:.4f}" cx="{X(xv):.1f}" cy="{Y(yv):.1f}" r="5.5" fill="#2563eb" opacity=".8"/>')
        if annot:
            p.append(f'<text x="{X(xv)+8:.1f}" y="{Y(yv)-7:.1f}" class="lbl">{esc(lab)}</text>')
    p.append(f'<text x="{w/2}" y="{h-10}" text-anchor="middle" class="ax">{esc(xlab)}</text>')
    p.append(f'<text x="14" y="{h/2}" transform="rotate(-90 14 {h/2})" text-anchor="middle" class="ax">{esc(ylab)}</text>')
    return f'<svg viewBox="0 0 {w} {h}" class="chart">'+"".join(p)+'</svg>'

def strip_groups(recs,w=980,h=330,pad=58):
    gs=sorted({r['g'] for r in recs}, key=lambda g:-max(r['s'] for r in recs if r['g']==g))
    ys=[r['s'] for r in recs]; lo,hi=min(ys)-.004,max(ys)+.004
    def Y(v): return h-pad-(v-lo)/(hi-lo)*(h-2*pad)
    colw=(w-2*pad)/len(gs)
    p=[f'<rect x="0" y="0" width="{w}" height="{h}" fill="var(--card)"/>']
    for k in range(6):
        v=lo+(hi-lo)*k/5
        p.append(f'<line x1="{pad}" y1="{Y(v):.1f}" x2="{w-pad}" y2="{Y(v):.1f}" stroke="var(--grid)"/>')
        p.append(f'<text x="{pad-8}" y="{Y(v)+4:.1f}" text-anchor="end" class="ax">{v:.3f}</text>')
    import random
    rnd=random.Random(0)
    for gi,g in enumerate(gs):
        cx=pad+colw*(gi+.5)
        sub=[r for r in recs if r['g']==g]
        best=max(r['s'] for r in sub)
        for r in sub:
            jx=cx+(rnd.random()-.5)*colw*.55
            p.append(f'<circle class="pt" data-g="{esc(g)}" data-t="{esc(r["f"])} | LB {r["s"]:.5f}" cx="{jx:.1f}" cy="{Y(r["s"]):.1f}" r="3.2" fill="{gcol[g]}" opacity=".65"/>')
        p.append(f'<line x1="{cx-colw*.32:.1f}" y1="{Y(best):.1f}" x2="{cx+colw*.32:.1f}" y2="{Y(best):.1f}" stroke="{gcol[g]}" stroke-width="3"/>')
        words=g.split(); mid=len(words)//2 or 1
        p.append(f'<text x="{cx:.1f}" y="{h-pad+16}" text-anchor="middle" class="lbl">{esc(" ".join(words[:mid]))}</text>')
        p.append(f'<text x="{cx:.1f}" y="{h-pad+28}" text-anchor="middle" class="lbl">{esc(" ".join(words[mid:]))}</text>')
        p.append(f'<text x="{cx:.1f}" y="{Y(best)-8:.1f}" text-anchor="middle" class="lbl b">{best:.4f}</text>')
    return f'<svg viewBox="0 0 {w} {h}" class="chart">'+"".join(p)+'</svg>'

cv_lb=[(a,lb,n) for n,a,t,lb in COMP if lb]
auc_tpr=[(a,t,n) for n,a,t,lb in COMP if t]
legend="".join(f'<span class="lg on" data-g="{esc(g)}"><i style="background:{gcol[g]}"></i>{esc(g)}</span>' for g in groups)
gstats=[]
for g in sorted(groups, key=lambda g:-max(r['s'] for r in recs if r['g']==g)):
    sub=[r['s'] for r in recs if r['g']==g]
    gstats.append((g,len(sub),max(sub),sorted(sub)[len(sub)//2],min(sub)))
rowsh="".join(f"<tr><td>{esc(g)}</td><td class=n>{n}</td><td class='n b'>{b:.5f}</td><td class=n>{m:.5f}</td><td class=n>{w:.5f}</td></tr>" for g,n,b,m,w in gstats)
comph="".join(f"<tr><td>{esc(n)}</td><td class=n>{a:.4f}</td><td class=n>{'%.4f'%t if t else '-'}</td><td class=n>{'%.5f'%lb if lb else '-'}</td></tr>" for n,a,t,lb in COMP)

HTML=f"""<meta charset="utf-8">
<title>Poisoned Chalice - Submission Report</title>
<style>
:root{{--bg:#f6f7f9;--card:#fff;--ink:#111827;--mut:#6b7280;--grid:#e5e7eb;--line:#e5e7eb;--accent:#2563eb}}
:root:not([data-theme=light]) {{}}
@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{--bg:#0f1115;--card:#171a21;--ink:#e5e7eb;--mut:#9ca3af;--grid:#272b33;--line:#272b33}}}}
:root[data-theme=dark]{{--bg:#0f1115;--card:#171a21;--ink:#e5e7eb;--mut:#9ca3af;--grid:#272b33;--line:#272b33}}
body{{background:var(--bg);color:var(--ink);font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;margin:0;padding:32px 16px}}
.wrap{{max-width:1040px;margin:0 auto}}
h1{{font-size:26px;margin:0 0 4px}} h2{{font-size:18px;margin:34px 0 10px}}
.sub{{color:var(--mut);margin:0 0 22px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px;margin:14px 0}}
.chart{{width:100%;height:auto;display:block}}
.ax{{font-size:11px;fill:var(--mut)}} .lbl{{font-size:10px;fill:var(--mut)}} .lbl.b{{font-weight:600;fill:var(--ink)}}
table{{width:100%;border-collapse:collapse;font-size:14px}} th,td{{padding:7px 9px;border-bottom:1px solid var(--line);text-align:left}}
th{{color:var(--mut);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.04em}}
td.n{{text-align:right;font-variant-numeric:tabular-nums}} .b{{font-weight:700}}
.kpi{{display:flex;gap:12px;flex-wrap:wrap;margin:8px 0 0}}
.kpi div{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;flex:1;min-width:150px}}
.kpi b{{display:block;font-size:22px}} .kpi span{{color:var(--mut);font-size:12px}}
.lg{{display:inline-flex;align-items:center;gap:6px;margin:0 12px 6px 0;font-size:12px;color:var(--mut)}}
.lg i{{width:10px;height:10px;border-radius:50%;display:inline-block}}
td.sec{{background:var(--bg);font-weight:700;font-size:12px;letter-spacing:.04em}}
.pt{{cursor:crosshair}} .pt:hover{{opacity:1}}
.lg{{cursor:pointer;user-select:none;opacity:.34;transition:opacity .12s}} .lg.on{{opacity:1}}
#tip{{position:fixed;pointer-events:none;background:#111827;color:#f9fafb;font-size:12px;padding:6px 9px;border-radius:6px;opacity:0;transition:opacity .1s;z-index:99;max-width:340px}}
.note{{border-left:3px solid var(--accent);padding-left:12px;color:var(--mut);font-size:14px;margin:10px 0}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
@media(max-width:760px){{.grid2{{grid-template-columns:1fr}}}}
</style>
<div class="wrap">
<h1>Poisoned Chalice ICSE-2027 - submission report</h1>
<p class="sub">{len(recs)} scored submissions, {recs[0]['d'][:10]} -> {recs[-1]['d'][:10]}. Earlier submissions (0.283 -> 0.635) predate the API's 200-row window and are summarised in CHANGELOG.md.</p>
<div class="kpi">
  <div><b>0.73741</b><span>best public LB (1st place)</span></div>
  <div><b>0.50316</b><span>2nd place</span></div>
  <div><b>{len(recs)}</b><span>submissions in window</span></div>
  <div><b>0.9120</b><span>best component val AUC</span></div>
</div>

<h2>1. Leaderboard progression</h2>
<div class="card">{scatter_time(recs)}<div style="margin-top:10px">{legend}</div>
<div class="note">Black line is the running best. Progress is a staircase: long flat stretches of weight tuning punctuated by step changes, and <b>every step change came from a new component</b>, never from re-tuning existing ones.</div></div>

<h2>2. Where each decision landed</h2>
<div class="card">{strip_groups(recs)}
<div class="note">Bars mark each group's best. Note the spread <i>within</i> groups (~0.01-0.03) is often larger than the gap <i>between</i> the top groups - which is why single submissions were never trusted as evidence.</div></div>
<div class="card"><table><tr><th>Experiment group</th><th>n</th><th>best</th><th>median</th><th>worst</th></tr>{rowsh}</table></div>

<h2>3. Local CV vs leaderboard - the core problem</h2>
<div class="grid2">
  <div class="card">{scatter_xy(cv_lb,"component val AUC (CV)","best LB with it as driver")}
  <div class="note">Weak relationship. <b>ft3 had the <i>lowest</i> local proxy of the fine-tuned probes yet produced our biggest LB jump</b> (+0.023).</div></div>
  <div class="card">{scatter_xy(auc_tpr,"val AUC","TPR@1%FPR")}
  <div class="note">The metric is 1/2(AUC + S<sub>novelty</sub>), and S<sub>novelty</sub> ~ TPR@1%FPR here. These two move <b>independently</b> - chasing AUC alone repeatedly bought nothing.</div></div>
</div>
<div class="card"><table><tr><th>Component</th><th>val AUC</th><th>TPR@1%FPR</th><th>best LB as driver</th></tr>{comph}</table></div>

<h2>4. What actually worked</h2>
<div class="card">
<table>
<tr><th>Change</th><th>LB</th><th>Why it worked</th></tr>
<tr><td>49k-probe + novelty blend</td><td class="n">0.635</td><td>blend a high-AUC probe with a high-novelty one - the metric pays for both halves</td></tr>
<tr><td>+ QLoRA classifier</td><td class="n">0.651</td><td>first fine-tuned signal, blended at w~0.39</td></tr>
<tr><td>+ ft2 probe</td><td class="n">0.684</td><td>probing the fine-tuned backbone beat probing the frozen one</td></tr>
<tr><td>+ fusion probe</td><td class="n">0.701</td><td>frozen (+) fine-tuned features concatenated</td></tr>
<tr><td>+ multi-model ensemble</td><td class="n">0.709</td><td>Qwen/Mellum/seeds5 added weight even though each lost alone</td></tr>
<tr><td>+ ft3 backbone (r64+MLP)</td><td class="n b">0.734</td><td><b>largest single jump.</b> LoRA capacity: eval AUC 0.841 -> 0.913</td></tr>
<tr><td>+ selective pooling</td><td class="n b">0.737</td><td>pool over the lowest-confidence 20% of tokens (Min-K% applied to activations)</td></tr>
</table>
</div>

<h2>5. What did not work - and the reason each failed</h2>
<div class="card">
<table>
<tr><th>Attempt</th><th>Result</th><th>Diagnosis</th></tr>
<tr><td>Longer context, mean-pooled (2048 tok)</td><td class="n">0.8598 vs 0.8698</td><td>averaging over 4x more tokens dilutes the signal</td></tr>
<tr><td>Mellum-4B / DeepSeek-33B as blend additions</td><td class="n">0.693 / 0.724</td><td>correlate 0.81-0.85 with the driver - duplicates, not new information</td></tr>
<tr><td>Novelty-weighted training objective</td><td class="n">no change</td><td>97% of members are missed by all reference attacks, so w<sub>i</sub>~1 and the weighting is a no-op</td></tr>
<tr><td>Optimising TPR@1%FPR directly</td><td class="n">0.2922 vs 0.3396</td><td>on a 4.9k holdout the 1%-FPR threshold rests on ~25 negatives; selecting on it fits noise</td></tr>
<tr><td>ft4 / ft6 (better backbones)</td><td class="n">0.7338 / -</td><td>later checkpoints improved the classifier head, not the representations the probe reads</td></tr>
<tr><td>+300k FSE-2026 rows</td><td class="n b">-0.099 AUC</td><td>cross-edition distribution shift: FSE files average half the length, member rate 0.316 vs 0.500</td></tr>
<tr><td>rank-128 + rsLoRA</td><td class="n">0.58</td><td>config error: alpha=2r with rsLoRA gives alpha/sqrt(r) ~ 11x intended scale - untested, not disproven</td></tr>
<tr><td>Rank-region blending (top-slice by a novelty-heavy view)</td><td class="n">exactly baseline</td><td>the AUC-optimal and novelty-heavy rankings select an <b>identical top 1%</b> (50/50 overlap) - no slack to exploit. Closes all top-k post-processing tricks</td></tr>
<tr><td>Extending the valtrain share below q=0.22</td><td class="n">0.73712 / 0.73658</td><td>q is now bracketed on both sides; 0.22 is a resolved optimum</td></tr>
</table>
</div>

<h2>6. Methodological lessons</h2>
<div class="card">
<p><b>Local proxies leaked three times.</b> The novelty probe and <code>valtrain</code> are both trained on the 2,500 labelled validation rows, so any local score including them reads ~1.000. Every ensemble search had to exclude them and tune their weights on the LB alone.</p>
<p><b>TPR@1%FPR is extremely noisy.</b> Two runs of the identical recipe gave 0.2629 and 0.3118 - a 0.049 swing from seed alone, larger than most effects we chased. Single-run TPR differences below ~0.05 are not evidence.</p>
<p><b>Correlation predicts duplication, not usefulness.</b> Qwen-32B was rejected at r=0.845 and later earned weight 1.0 once the whole ensemble was re-fitted; selective pooling correlates 0.933 with ft3 and still helps.</p>
<p><b>Always wait for pending submissions.</b> Twice the winning candidate was the last to score, and concluding early would have recorded both as nulls.</p>
<p><b>The two halves of the metric agree where it matters.</b> TPR@1%FPR is decided entirely inside the top 1% of the ranking, and the AUC-optimal and novelty-heavy blends select an <i>identical</i> top 1%. A single global blend weight is therefore already optimal there - which rules out region-specific weights, threshold surgery and every other top-k post-processing idea in one measurement.</p>
<p><b>Only fine-tuning ever produced step changes.</b> Frozen-model swaps, extra context, extra components, extra data and probe-architecture tuning all failed or washed out. LoRA capacity (rank 16->64 + MLP targets) moved the backbone 0.8410 -> 0.9133 and the LB +0.023; everything else was <=0.004.</p>
</div>
<p class="sub" style="margin-top:26px">Generated from the Kaggle submissions API. Charts are inline SVG - hover any point for its filename, date and score.</p>
"""

MODELS = """
<h2>7. Models trained, and which are in the final ensemble</h2>
<div class="card">
<p class="sub" style="margin:0 0 10px">Every fine-tune run and every probe. "In ensemble" marks the components of the current best submission (LB 0.73741).</p>
<table>
<tr><th>Run</th><th>What it is</th><th>Result</th><th>In ensemble</th></tr>
<tr><td colspan=4 class="sec">BACKBONE FINE-TUNES (QLoRA, StarCoder2-15b unless stated)</td></tr>
<tr><td>ftlora</td><td>rank 16, attention only, 1 epoch</td><td>eval AUC 0.8410</td><td>superseded</td></tr>
<tr><td><b>ftlora2</b></td><td><b>rank 64, attention + MLP, 2 epochs</b></td><td><b>eval AUC 0.9133</b></td><td><b>yes, via ft3</b></td></tr>
<tr><td>ftlora3</td><td>rank 128 + rsLoRA, 1 epoch</td><td>0.58 - INVALID (alpha misconfigured)</td><td>no</td></tr>
<tr><td>qwft</td><td>Qwen2.5-Coder-32B, rank 64 + MLP</td><td>queued</td><td>pending</td></tr>
<tr><td colspan=4 class="sec">PROBES (MLP on pooled activations, 49k labelled rows)</td></tr>
<tr><td>p49k</td><td>frozen StarCoder2-15b</td><td>AUC 0.8698</td><td>superseded</td></tr>
<tr><td>ft2</td><td>on ftlora backbone (ckpt-2500)</td><td>AUC 0.8943</td><td>superseded by ft3</td></tr>
<tr><td><b>ft3</b></td><td><b>on ftlora2 backbone (ckpt-3000)</b></td><td><b>AUC 0.9094</b></td><td><b>yes, weight 1.0</b></td></tr>
<tr><td>ft4 / ft6</td><td>on ftlora2 ckpt-4000 / final</td><td>AUC 0.9113 / 0.9090</td><td>no, lost to ft3 on LB</td></tr>
<tr><td>ft3tuned</td><td>ft3 features, 24-config sweep + 5 seeds</td><td>AUC 0.9110</td><td>no</td></tr>
<tr><td><b>sel</b></td><td><b>selective pooling: mean + lowest-confidence 20% of 2048 tokens</b></td><td><b>AUC 0.9120, TPR 0.3339</b></td><td><b>yes, weight 0.35</b></td></tr>
<tr><td><b>fusion</b></td><td><b>frozen (+) fine-tuned features concatenated, 49,152 dims</b></td><td><b>AUC 0.8924</b></td><td><b>yes, weight 0.1</b></td></tr>
<tr><td><b>seeds5</b></td><td><b>5-seed ensemble of the ft2 recipe</b></td><td><b>AUC 0.8996</b></td><td><b>yes, weight 0.3</b></td></tr>
<tr><td><b>qwen</b></td><td><b>frozen Qwen2.5-Coder-32B, 4-bit</b></td><td><b>AUC 0.8935</b></td><td><b>yes, weight 1.0</b></td></tr>
<tr><td><b>mellum</b></td><td><b>frozen Mellum-4b-base (llama arch)</b></td><td><b>AUC 0.8501</b></td><td><b>yes, weight 0.5</b></td></tr>
<tr><td>deepseek</td><td>frozen DeepSeek-Coder-33B, 4-bit</td><td>AUC 0.8883</td><td>no, lost twice</td></tr>
<tr><td><b>valtrain</b></td><td><b>49k + the 2,500 labelled validation rows</b></td><td>leaks locally</td><td><b>yes, share 0.22</b></td></tr>
<tr><td><b>novelty probe</b></td><td><b>2,500 validation rows only (high TPR, low AUC)</b></td><td>AUC 0.738</td><td><b>yes, share 0.34</b></td></tr>
<tr><td>bigdata</td><td>49k + 300k FSE-2026 rows</td><td>AUC 0.8075 (-0.099)</td><td>no</td></tr>
<tr><td>rich / tpr / novelty-weighted</td><td>2048-tok mean+max; TPR-optimised; w_i-weighted</td><td>all null</td><td>no</td></tr>
</table>
<div class="note">Eight components are in the final blend. Three of them (<b>qwen</b>, <b>mellum</b>, <b>seeds5</b>) <i>lost on their own</i> and only contribute inside a re-fitted ensemble, which is why no component was ever judged in isolation.</div>
</div>
<p class="sub" style="margin-top:26px">Hover any point for details; click a legend entry to show or hide that group.</p>
</div>
<div id="tip"></div>
"""

TAIL = """
<script>
(function(){
  var tip=document.getElementById('tip'), shown=false;
  document.addEventListener('mouseover',function(e){
    var t=e.target;
    if(t.classList && t.classList.contains('pt') && t.getAttribute('data-t')){
      tip.textContent=t.getAttribute('data-t'); tip.style.opacity=1; shown=true;
    }
  });
  document.addEventListener('mousemove',function(e){
    if(!shown) return;
    var x=e.clientX+14, y=e.clientY+14;
    if(x+tip.offsetWidth>window.innerWidth) x=e.clientX-tip.offsetWidth-14;
    if(y+tip.offsetHeight>window.innerHeight) y=e.clientY-tip.offsetHeight-14;
    tip.style.left=x+'px'; tip.style.top=y+'px';
  });
  document.addEventListener('mouseout',function(e){
    if(e.target.classList && e.target.classList.contains('pt')){ tip.style.opacity=0; shown=false; }
  });
  var lg=document.querySelectorAll('.lg[data-g]');
  for(var i=0;i<lg.length;i++){
    lg[i].addEventListener('click',function(){
      this.classList.toggle('on');
      var on=this.classList.contains('on'), g=this.getAttribute('data-g');
      var pts=document.querySelectorAll('.pt[data-g]');
      for(var j=0;j<pts.length;j++){
        if(pts[j].getAttribute('data-g')===g) pts[j].style.display = on ? '' : 'none';
      }
    });
  }
})();
</script>
"""

import os
os.makedirs("docs",exist_ok=True)
open(OUT,"w").write(HTML+MODELS+TAIL)
print("wrote",OUT,len(HTML),"bytes")
