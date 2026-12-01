"""Stage-2 run, end to end, the way the organisers will execute it: one A100, offline, fresh process.

  1. train a LoRA classifier on the TARGET model (MODEL_PATH) with train.csv labels (+ optional extra
     labelled rows, e.g. the revealed validation half for the final run)
  2. score the manifest with the target adapter
  3. score the manifest with each shipped helper (trimmed model + pre-trained adapter from <pkg>)
  4. per-language rank-normalise every score and sum -> <out> (sample_id,membership_score)
Logs wall time per stage, peak GPU memory, peak host RAM and the package size on disk.
"""
import os, sys, gc, time, json, glob, argparse, hashlib, resource, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s2_lora import train_lora
from s2_extract import load_tok
from scipy.stats import rankdata

ap = argparse.ArgumentParser()
ap.add_argument("--target", default=os.environ.get("MODEL_PATH"), help="target model dir (MODEL_PATH)")
ap.add_argument("--manifest", required=True); ap.add_argument("--train", required=True)
ap.add_argument("--extra-labels", default=None, help="csv with sample_id,content,membership added to target training")
ap.add_argument("--pkg", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--target-budget-h", type=float, default=10.0)
ap.add_argument("--helpers", default="all", help="comma list of package helper names, or 'all', or 'none'")
ap.add_argument("--reuse-target", default=None, help="saved target_scores.npy: skip target training (rehearsal restarts only)")
ap.add_argument("--work", default=None, help="dir for per-component score files (default: next to --out)")
a = ap.parse_args()
T0 = time.time(); log = lambda *x: print(f"[{(time.time()-T0)/60:7.1f} min]", *x, flush=True)
work = a.work or os.path.dirname(os.path.abspath(a.out)); os.makedirs(work, exist_ok=True)
stats = {}


def resources(tag):
    g = torch.cuda.max_memory_allocated() / 2**30; r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    stats[tag] = dict(minutes=round((time.time() - T0) / 60, 1), peak_gpu_gib=round(g, 1), peak_ram_gib=round(r, 1))
    log(f"{tag}: peak GPU {g:.1f} GiB, peak RAM {r:.1f} GiB"); torch.cuda.reset_peak_memory_stats()


def free():
    gc.collect(); torch.cuda.empty_cache()


man = pd.read_csv(a.manifest); texts = man.content.fillna("").astype(str).tolist()
lang = man.sample_id.str.split("-").str[0].values
log(f"manifest {len(man)} rows; target {a.target}; GPU {torch.cuda.get_device_name(0)}")
pkg_gib = sum(os.path.getsize(f) for f in glob.glob(f"{a.pkg}/**/*", recursive=True) if os.path.isfile(f)) / 2**30
log(f"package on disk: {pkg_gib:.1f} GiB")
comps = {}

# ---- 1-2. target model: train at run time, then score ----
if a.reuse_target:                           # rehearsal restarts only: the real run always trains
    comps["target"] = np.load(a.reuse_target); log("target scores reused from", a.reuse_target)
else:
    tr = pd.read_csv(a.train).dropna(subset=["membership", "content"])
    if a.extra_labels:
        ex = pd.read_csv(a.extra_labels).dropna(subset=["membership", "content"]); tr = pd.concat([tr, ex], ignore_index=True)
    sel = np.array([int(hashlib.md5(str(x).encode()).hexdigest(), 16) % 33 == 0 for x in tr.sample_id])
    y = (tr.membership == "member").values.astype(np.float32)
    log(f"target training rows {int((~sel).sum())}, selection rows {int(sel.sum())}")
    # a run either takes off by step 1,000 (selection AUC ~0.76) or stays stuck near 0.6 and ends far worse
    # (measured, about 1 in 5 runs): check at the first evaluation and restart with a new seed, up to 3 times
    for attempt in range(4):
        score, info = train_lora(a.target, load_tok(a.target), tr.content.values[~sel].tolist(), y[~sel],
                                 tr.content.values[sel].tolist(), y[sel], a.target_budget_h * 3600 - (time.time() - T0),
                                 dtype=torch.bfloat16, device="cuda:0", eval_every=1000, log=log, epochs=3, max_len=512,
                                 depth=0.5, rank=128, lr=5e-5, seed=100 * attempt, abort_below=0.70 if attempt < 3 else None)
        if not info.get("aborted"):
            break
        log(f"target training stuck at the start (attempt {attempt + 1}) -> restarting with seed {100 * (attempt + 1)}")
        del score, info; free()
    comps["target"] = np.asarray(score(texts), np.float64); np.save(f"{work}/target_scores.npy", comps["target"])
    log(f"target done: sel AUC {info['best_auc']:.4f} at step {info['best_step']}")
    del score, info; free(); resources("target")

# ---- 3. shipped helpers ----
names = sorted(os.path.basename(p)[:-3] for p in glob.glob(f"{a.pkg}/adapters/*.pt"))
if a.helpers == "none":
    names = []
elif a.helpers != "all":
    names = [n for n in names if n in a.helpers.split(",")]
for n in names:
    ck = torch.load(f"{a.pkg}/adapters/{n}.pt", map_location="cpu", weights_only=False)
    mp = os.path.join(a.pkg, ck["model_path"]); cfg = {k: v for k, v in ck["config"].items() if k != "score_chunks"}
    sc, hinfo = train_lora(mp, load_tok(mp), ["x"], np.zeros(1, np.float32), ["x"], np.zeros(1), 3600, dtype=torch.bfloat16,
                       device="cuda:0", log=log, init_state=ck["lora_head_state"], skip_train=True, **cfg)
    comps[n] = np.asarray(sc(texts), np.float64); np.save(f"{work}/{n}_scores.npy", comps[n])
    del sc, hinfo, ck; free(); resources(f"helper {n}")

# ---- 4. fuse ----
def langnorm(s):
    o = np.zeros(len(s))
    for k in np.unique(lang):
        m = lang == k; o[m] = rankdata(s[m]) / m.sum()
    return o
final = sum(langnorm(s) for s in comps.values()) / len(comps)
pd.DataFrame({"sample_id": man.sample_id, "membership_score": final}).to_csv(a.out, index=False)
stats["total_minutes"] = round((time.time() - T0) / 60, 1); stats["package_gib"] = round(pkg_gib, 1)
log("wrote", a.out, "components", list(comps)); log("STATS", json.dumps(stats))
