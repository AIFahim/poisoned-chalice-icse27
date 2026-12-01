"""Stage-2 entry (team AlienX): a calibrated membership attack on the TARGET model.

Organiser rules this follows (Kaggle topic 744892): the signal must come from the target model, so the
pipeline must not detect membership with the target removed; the held-out target may be trained on
different data, so probes must target the model and not the data; train.csv may be used to calibrate
an attack. Nothing here is a classifier over file content or hidden states. Per file it computes
  1. target attack signals, one forward pass:      loss, head loss, Min-K 20%, Min-K++ 20%, zlib ratio,
                                                   entropy, top-1 accuracy, loss std   (s2_extract)
  2. target loss-landscape signals, fwd+backward:  token log-prob and Min-K++ deciles, per-layer
                                                   gradient norms, per-layer FFN activity  (s2_feat_rich)
  3. FSD (ICLR'25) on the target:                  LoRA-tune the target briefly on known NON-members,
                                                   loss / Min-K / Min-K++ before, after, and deltas
  4. target-minus-reference differences of (1) for frozen DeepSeek-Coder 33b / 6.7b. Both were checked
     to be near the no-model floor on their own (S 0.307 / 0.308 vs 0.27), so they serve only as a
     difficulty baseline for the target and never detect membership by themselves.
A gradient-boosted calibrator is fitted on a 20k train.csv sample (labels only) and scores the manifest.
Output: <out> with sample_id,membership_score.
"""
import os, sys, gc, time, json, argparse, resource, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s2_extract import load_tok, load_causal, featurize
from s2_feat_rich import run as rich_run
from s2_fsd import token_stats
from s2_lora import LoRALinear, add_lora, lora_targets, _batches
from sklearn.ensemble import HistGradientBoostingClassifier

ap = argparse.ArgumentParser()
ap.add_argument("--target", default=os.environ.get("MODEL_PATH"), help="target model dir (MODEL_PATH)")
ap.add_argument("--manifest", required=True, help="csv with sample_id,content (labels ignored)")
ap.add_argument("--train", required=True)
ap.add_argument("--pkg", default=None, help="dir with refs/<name>/ (HF model) and ref_feats/<name>_cal_scalars.npy")
ap.add_argument("--refs", default="ds33,ds67", help="comma list of reference names in <pkg>/refs, or 'none'")
ap.add_argument("--out", required=True)
ap.add_argument("--n-cal", type=int, default=20000); ap.add_argument("--n-fsd", type=int, default=2000)
ap.add_argument("--max-len", type=int, default=1024); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ref-max-len", type=int, default=None, help="reference context (default --max-len); must match ref_feats")
ap.add_argument("--work", default=None, help="dir for intermediate feature files (default: next to --out)")
a = ap.parse_args()
T0 = time.time(); log = lambda *x: print(f"[{(time.time()-T0)/60:7.1f} min]", *x, flush=True)
work = a.work or os.path.dirname(os.path.abspath(a.out)); os.makedirs(work, exist_ok=True)
# bf16 needs Ampere+ (A100/H100); older GPUs (T4, V100) emulate it slowly, so they run fp16
DT = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
SIG = [0, 1, 2, 3, 4, 5, 6, 7]                         # s2_extract SCALARS minus ntok (length is not behaviour)
stats = {}


def mark(tag):
    g = torch.cuda.max_memory_allocated() / 2**30; r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    stats[tag] = dict(minutes=round((time.time() - T0) / 60, 1), peak_gpu_gib=round(g, 1), peak_ram_gib=round(r, 1))
    log(f"{tag}: peak GPU {g:.1f} GiB, peak RAM {r:.1f} GiB"); torch.cuda.reset_peak_memory_stats()


def free():
    gc.collect(); torch.cuda.empty_cache()


# ---- data: calibration sample (train.csv labels) + FSD non-members disjoint from it ----
man = pd.read_csv(a.manifest); man["content"] = man.content.fillna("").astype(str)
tr = pd.read_csv(a.train).dropna(subset=["membership"]); tr["content"] = tr.content.fillna("").astype(str)
cal = tr.sample(n=min(a.n_cal, len(tr)), random_state=a.seed)
rest = tr.drop(cal.index); fsd_rows = rest[rest.membership == "non-member"].sample(n=min(a.n_fsd, (rest.membership == "non-member").sum()), random_state=a.seed)
ycal = (cal.membership == "member").values.astype(int)
texts = cal.content.tolist() + man.content.tolist(); nC = len(cal)
log(f"calibration {nC} rows ({ycal.mean():.2f} members), FSD {len(fsd_rows)} non-members, manifest {len(man)} rows")
log(f"target {a.target}; GPU {torch.cuda.get_device_name(0)}")

# ---- 1. frozen references first, on an empty GPU (a 33B reference needs ~66 GB: loading it after the
#      target can fail on cached-but-unreleasable memory). Precomputed calibration rows are looked up by
#      sample_id, the manifest is scored live. A reference that cannot run is skipped, never fatal. ----
REFS = [] if a.refs == "none" or not a.pkg else a.refs.split(",")
RSC = {}
for r in REFS:
    rdir = f"{a.pkg}/refs/{r}"; pre = f"{a.pkg}/ref_feats/{r}_cal"
    ok = False
    if os.path.exists(pre + "_scalars.npy"):
        ids_ = pd.read_csv(pre + "_ids.csv").sample_id.values; pid = pd.Series(np.arange(len(ids_)), index=ids_)
        ok = cal.sample_id.isin(pid.index).all()
    try:
        rtok = load_tok(rdir); rm = load_causal(rdir, dtype=DT, device_map="cuda").eval()
        f_, rsc = featurize(man.content.tolist() if ok else texts, rtok, rm, a.ref_max_len or a.max_len,
                            tok_budget=8192, log=log, tag=f"ref {r}")
        del f_, rm
    except (torch.cuda.OutOfMemoryError, OSError, ValueError, RuntimeError) as e:
        log(f"ref {r} SKIPPED ({type(e).__name__}: {str(e)[:150]})"); rm = None
    else:
        RSC[r] = np.concatenate([np.load(pre + "_scalars.npy")[pid[cal.sample_id].values], rsc]) if ok else rsc
        log(f"ref {r}: calibration features {'precomputed' if ok else 'computed live'}")
    rm = None; free(); mark(f"ref {r}")

# ---- 2-4. target model ----
tok = load_tok(a.target)
model = load_causal(a.target, dtype=DT, device_map="cuda").eval()
for p in model.parameters():
    p.requires_grad_(False)
feats, sc = featurize(texts, tok, model, a.max_len, tok_budget=8192, log=log, tag="target")
del feats; free(); np.save(f"{work}/t_scalars.npy", sc); mark("target signals")
budget = 8192                                          # fwd+bwd is the memory peak: halve the batch on OOM
while True:
    try:
        _, FF, HI, G = rich_run(texts, tok, model, a.max_len, tok_budget=budget, log=log, tag="target-rich", keep_rich=False)
        break
    except torch.cuda.OutOfMemoryError:
        if budget <= a.max_len:
            raise
        budget //= 2
    model.zero_grad(set_to_none=True); free(); log(f"target-rich OOM -> token budget {budget}")   # outside except:
                                                   # the traceback there still pins the failed batch's tensors
np.save(f"{work}/t_ffn.npy", FF); np.save(f"{work}/t_hist.npy", HI); np.save(f"{work}/t_grad.npy", G); mark("target landscape")

dev = model.get_input_embeddings().weight.device
add_lora(model, lora_targets(model), 16, 32)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
loras = [m for m in model.modules() if isinstance(m, LoRALinear)]
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
enc = tok(fsd_rows.content.tolist(), truncation=True, max_length=512)["input_ids"]
pad = tok.pad_token_id; model.train(); rng = np.random.RandomState(1)
for ep in range(2):
    for j, ids, am in _batches(enc, list(rng.permutation(len(enc))), 8, pad):
        ids = ids.to(dev); am = am.to(dev); lab = ids.masked_fill(am == 0, -100)
        with torch.autocast("cuda", dtype=DT):
            loss = model(input_ids=ids, attention_mask=am, labels=lab, use_cache=False).loss
        loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    log(f"FSD epoch {ep} loss {loss.item():.4f}")
model.eval()
ft = token_stats(model, tok, texts, 512, dev, dtype=DT)
for m in loras:
    m.saved = m.scale; m.scale = 0.0                    # adapter off -> the untouched target
base = token_stats(model, tok, texts, 512, dev, dtype=DT)
FSD = np.concatenate([base, ft, base - ft, (base - ft) / (np.abs(base) + 1e-3)], 1)
np.save(f"{work}/t_fsd.npy", FSD); del model, opt, params, loras; free(); mark("target FSD")

# ---- 5. calibrate on train.csv, score the manifest ----
diffs = [sc[:, SIG] - RSC[r][:, SIG] for r in RSC]       # target minus reference, per signal
Xall = np.hstack([sc[:, SIG], HI, G, FF, FSD] + diffs).astype(np.float64)
Xall[~np.isfinite(Xall)] = 0
p = np.mean([HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, random_state=s)
             .fit(Xall[:nC], ycal).predict_proba(Xall[nC:])[:, 1] for s in (0, 1, 2)], 0)
pd.DataFrame({"sample_id": man.sample_id, "membership_score": p}).to_csv(a.out, index=False)
stats["total_minutes"] = round((time.time() - T0) / 60, 1); stats["features"] = int(Xall.shape[1]); stats["refs"] = list(RSC)
log("wrote", a.out); log("STATS", json.dumps(stats))
