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
from s2_extract import load_tok, load_causal, featurize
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
ap.add_argument("--zeroshot-weight", type=float, default=0.25, help="fusion weight of the untrained target's loss, used "
                "only if training on the target fails (0.25 costs ~0.01 S vs. leaving the target out, measured on the "
                "revealed validation rows, and keeps the target in every file's score)")
ap.add_argument("--smoke-train-rows", type=int, default=0, help="quick test only: train the target on this many rows "
                "(0 = all of train.csv, the real run)")
ap.add_argument("--smoke-max-steps", type=int, default=None, help="quick test only: stop target training after this many updates")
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


man = pd.read_csv(a.manifest)
# the evaluation file has the columns of validation.csv (organisers); fail loudly with the columns seen otherwise
for col, alts in (("sample_id", ("id", "file_id")), ("content", ("code", "text", "source"))):
    if col not in man.columns:
        alt = next((c for c in alts if c in man.columns), None)
        if alt is None:
            raise SystemExit(f"manifest {a.manifest} has no '{col}' column (columns: {list(man.columns)})")
        man = man.rename(columns={alt: col})
texts = man.content.fillna("").astype(str).tolist()
# fusion ranks within each language: sample_id is "<language>-<sha256>"; plain numpy strings because pandas 3
# (the starter container) returns Arrow-backed arrays from .values. Any other id format: one global group.
lang = np.asarray(man.sample_id.astype(str).str.split("-").str[0].tolist(), dtype=object)
_, _cnt = np.unique(lang, return_counts=True)
if len(_cnt) > 20 or _cnt.min() < 20:
    lang = np.full(len(man), "all", dtype=object)
log(f"manifest {len(man)} rows ({len(np.unique(lang))} language groups); target {a.target}; GPU {torch.cuda.get_device_name(0)}")
pkg_gib = sum(os.path.getsize(f) for f in glob.glob(f"{a.pkg}/**/*", recursive=True) if os.path.isfile(f)) / 2**30
log(f"package on disk: {pkg_gib:.1f} GiB")
comps = {}; W = {}                              # component scores and fusion weights (default 1)

def langnorm(s):
    o = np.zeros(len(s)); s = np.nan_to_num(np.asarray(s, np.float64))
    for k in np.unique(lang):
        m = lang == k; o[m] = rankdata(s[m]) / m.sum()
    return o


def write_out():
    """Fuse every component finished so far and (re)write the submission, so a later hard crash (killed process,
    fatal CUDA error) still leaves a valid file with the scores computed up to that point."""
    final = sum(W.get(k, 1.0) * langnorm(c) for k, c in comps.items()) / sum(W.get(k, 1.0) for k in comps)
    tmp = a.out + ".tmp"
    pd.DataFrame({"sample_id": man.sample_id, "membership_score": final}).to_csv(tmp, index=False)
    os.replace(tmp, a.out)                       # atomic: the file on disk is always complete
    log("wrote", a.out, "with components", list(comps))


def safe_resources(tag):
    try:
        resources(tag)
    except Exception as e:                       # reporting must never stop the run
        log(f"(resource report for {tag} failed: {type(e).__name__})")


# ---- 1-2. target model: train at run time, then score ----
if a.reuse_target:                           # rehearsal restarts only: the real run always trains
    comps["target"] = np.load(a.reuse_target); log("target scores reused from", a.reuse_target); write_out()
else:
    try:
        tr = pd.read_csv(a.train).dropna(subset=["membership", "content"])
        if a.extra_labels:
            ex = pd.read_csv(a.extra_labels).dropna(subset=["membership", "content"]); tr = pd.concat([tr, ex], ignore_index=True)
        if a.smoke_train_rows:
            tr = tr.sample(n=min(a.smoke_train_rows, len(tr)), random_state=0).reset_index(drop=True)
            log(f"QUICK TEST: target trained on {len(tr)} rows only")
        sel = np.array([int(hashlib.md5(str(x).encode()).hexdigest(), 16) % 33 == 0 for x in tr.sample_id])
        y = (tr.membership.astype(str) == "member").to_numpy(dtype=np.float32)
        trc = np.asarray(tr.content.astype(str).tolist(), dtype=object)
        log(f"target training rows {int((~sel).sum())}, selection rows {int(sel.sum())}")
        # a run either takes off by step 1,000 (selection AUC ~0.76) or stays stuck near 0.6 and ends far worse
        # (measured, about 1 in 5 runs): check at the first evaluation and restart with a new seed, up to 3 times
        for attempt in range(4):
            score, info = train_lora(a.target, load_tok(a.target), trc[~sel].tolist(), y[~sel],
                                     trc[sel].tolist(), y[sel], a.target_budget_h * 3600 - (time.time() - T0),
                                     dtype=torch.bfloat16, device="cuda:0", eval_every=1000, log=log, epochs=3, max_len=512,
                                     depth=0.5, rank=128, lr=5e-5, seed=100 * attempt, max_steps=a.smoke_max_steps,
                                     abort_below=None if a.smoke_train_rows else (0.70 if attempt < 3 else None))
            if not info.get("aborted"):
                break
            log(f"target training stuck at the start (attempt {attempt + 1}) -> restarting with seed {100 * (attempt + 1)}")
            del score, info; free()
        comps["target"] = np.asarray(score(texts), np.float64); np.save(f"{work}/target_scores.npy", comps["target"])
        log(f"target done: sel AUC {info['best_auc']:.4f} at step {info['best_step']}")
        del score, info; free(); write_out(); safe_resources("target")
    except Exception as e:                      # never lose the whole run: fuse whatever finished
        import traceback; traceback.print_exc(); log(f"TARGET STAGE FAILED ({type(e).__name__}); continuing")
        score = info = None; free()            # drop the half-trained model before the helpers load
        # keep the target in the result: score every file with the UNTRAINED target (mean token loss of the first
        # 512 tokens; lower loss = more likely a member), with a small fusion weight
        try:
            log("falling back to the untrained target model: per-file loss")
            ztok = load_tok(a.target)
            zm = load_causal(a.target, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda").eval()
            _, zsc = featurize(texts, ztok, zm, max_len=512, log=log, tag="target-zeroshot")
            z = -zsc[:, 0].astype(np.float64)
            short = zsc[:, 8] < 3                  # files too short to score keep neutral (median) values
            if short.any() and (~short).any():
                z[short] = np.median(z[~short])
            comps["target_zeroshot"] = z; W["target_zeroshot"] = a.zeroshot_weight
            np.save(f"{work}/target_zeroshot_scores.npy", z)
            del zm, ztok, zsc; free(); write_out(); safe_resources("target zero-shot")
            log(f"target zero-shot fallback done (fusion weight {a.zeroshot_weight})")
        except Exception as e2:
            traceback.print_exc(); log(f"TARGET ZERO-SHOT FALLBACK FAILED ({type(e2).__name__}); continuing with the helpers")
            zm = None; free()

# ---- 3. shipped helpers ----
names = sorted(os.path.basename(p)[:-3] for p in glob.glob(f"{a.pkg}/adapters/*.pt"))
if a.helpers == "none":
    names = []
elif a.helpers != "all":
    names = [n for n in names if n in a.helpers.split(",")]
for n in names:
    try:
        ck = torch.load(f"{a.pkg}/adapters/{n}.pt", map_location="cpu", weights_only=False)
        mp = os.path.join(a.pkg, ck["model_path"]); cfg = {k: v for k, v in ck["config"].items() if k != "score_chunks"}
        sc, hinfo = train_lora(mp, load_tok(mp), ["x"], np.zeros(1, np.float32), ["x"], np.zeros(1), 3600, dtype=torch.bfloat16,
                           device="cuda:0", log=log, init_state=ck["lora_head_state"], skip_train=True, **cfg)
        comps[n] = np.asarray(sc(texts), np.float64); np.save(f"{work}/{n}_scores.npy", comps[n])
        del sc, hinfo, ck
        write_out()
    except Exception as e:                       # one failed helper must not cost the submission
        import traceback; traceback.print_exc(); log(f"HELPER {n} FAILED ({type(e).__name__}); continuing")
        sc = hinfo = ck = None
    try:
        free()
    except Exception:
        pass
    safe_resources(f"helper {n}")

# ---- 4. final file ----
if not comps:                                    # nothing scored: still leave a well-formed file, then fail loudly
    pd.DataFrame({"sample_id": man.sample_id, "membership_score": 0.5}).to_csv(a.out, index=False)
    log("ALL COMPONENTS FAILED: wrote a constant placeholder", a.out, "- see the errors above")
    raise SystemExit(1)
write_out()
stats["total_minutes"] = round((time.time() - T0) / 60, 1); stats["package_gib"] = round(pkg_gib, 1)
log("final components", list(comps)); log("STATS", json.dumps(stats))
