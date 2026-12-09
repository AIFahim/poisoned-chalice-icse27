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
from s2_lora import train_lora, call_model, _first_tensor, decoder_layers, text_config, vocab_limit, model_device, _cfg_int, CONTEXT_ATTRS
from s2_extract import load_tok, load_causal, encode_texts, pad_id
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
CUDA = torch.cuda.is_available()
DEVICE = "cuda:0" if CUDA else "cpu"                # CPU only for tests: the real run needs the GPU
DTYPE = torch.bfloat16 if CUDA else torch.float32    # many CPUs cannot run bf16 backward
EXIT = {"ok": 0, "nothing": 1, "target_unused": 2}


def resources(tag):
    g = torch.cuda.max_memory_allocated() / 2**30 if CUDA else 0.0
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    stats[tag] = dict(minutes=round((time.time() - T0) / 60, 1), peak_gpu_gib=round(g, 1), peak_ram_gib=round(r, 1))
    log(f"{tag}: peak GPU {g:.1f} GiB, peak RAM {r:.1f} GiB")
    if CUDA:
        torch.cuda.reset_peak_memory_stats()


def free():
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()


@torch.no_grad()
def zero_shot_loss(texts, tok, model, max_len=512, tok_budget=16384):
    """Mean token loss of the untrained target on each file's first max_len tokens (lower = more likely a
    member), for any causal LM: robust tokenisation, the first call form the model accepts, OOM back-off."""
    dev = model_device(model); V = vocab_limit(model); pad = pad_id(tok)
    _, ctx = _cfg_int(text_config(model), CONTEXT_ATTRS)
    if ctx is not None and 16 <= ctx < max_len:
        max_len = ctx
    enc = encode_texts(tok, texts, max_len)
    if V is not None:
        fb = pad if pad < V else 0
        enc = [[i if 0 <= i < V else fb for i in e] for e in enc]
        pad = pad if pad < V else 0
    nll = np.full(len(enc), np.nan); state = {}; order = sorted(range(len(enc)), key=lambda i: -len(enc[i]))
    i0, cap = 0, 64
    while i0 < len(order):
        T = max(2, len(enc[order[i0]])); bs = max(1, min(cap, tok_budget // T)); idx = order[i0:i0 + bs]
        try:
            ids = torch.full((len(idx), T), pad, dtype=torch.long); am = torch.zeros((len(idx), T), dtype=torch.long)
            for r, i in enumerate(idx):
                ids[r, :len(enc[i])] = torch.tensor(enc[i], dtype=torch.long); am[r, :len(enc[i])] = 1
            ids, am = ids.to(dev), am.to(dev)
            with torch.autocast(dev.type, dtype=DTYPE, enabled=DTYPE != torch.float32):
                o = call_model(model, ids, am, state)
            lg = getattr(o, "logits", None)
            lg = lg if lg is not None else _first_tensor(o)
            lp = torch.log_softmax(lg[:, :-1].float(), -1).gather(2, ids[:, 1:, None]).squeeze(2)
            m = am[:, 1:].float(); n = m.sum(1)
            v = (-(lp * m).sum(1) / n.clamp_min(1)).cpu().numpy()
            for r, i in enumerate(idx):
                nll[i] = v[r] if n[r] > 0 else np.nan
            i0 += len(idx)
        except torch.cuda.OutOfMemoryError:
            free()
            if cap == 1:
                enc[order[i0]] = enc[order[i0]][:max(2, len(enc[order[i0]]) // 2)]
            cap = max(1, min(cap, bs) // 2)
    z = -nll
    if np.isfinite(z).any():
        z[~np.isfinite(z)] = np.median(z[np.isfinite(z)])  # files too short to score: neutral value
    return np.nan_to_num(z)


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
log(f"manifest {len(man)} rows ({len(np.unique(lang))} language groups); target {a.target}; "
    f"device {torch.cuda.get_device_name(0) if CUDA else 'CPU (no GPU found)'}")
pkg_gib = sum(os.path.getsize(f) for f in glob.glob(f"{a.pkg}/**/*", recursive=True) if os.path.isfile(f)) / 2**30
log(f"package on disk: {pkg_gib:.1f} GiB")
comps = {}; W = {}                              # component scores and fusion weights (default 1)
failures = []; target_mode = None               # what went wrong, and how the target model was used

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
import traceback
TD = {}                                          # target training data


def stage(name, fn):
    """Run fn(); on any error print it, record it and return False. The error and its traceback (which still hold
    the failed attempt's model) are released before the GPU cache is emptied, so the next fallback has the memory."""
    ok = False
    try:
        fn(); ok = True
    except Exception as e:
        traceback.print_exc(); msg = f"{type(e).__name__}: {str(e)[:300]}"
        log(f"{name.upper()} FAILED ({msg[:200]})"); failures.append(f"{name}: {msg}")
    free()
    return ok


def target_data():
    tr = pd.read_csv(a.train).dropna(subset=["membership", "content"])
    if a.extra_labels:
        ex = pd.read_csv(a.extra_labels).dropna(subset=["membership", "content"]); tr = pd.concat([tr, ex], ignore_index=True)
    if a.smoke_train_rows:
        tr = tr.sample(n=min(a.smoke_train_rows, len(tr)), random_state=0).reset_index(drop=True)
        log(f"QUICK TEST: target trained on {len(tr)} rows only")
    sel = np.array([int(hashlib.md5(str(x).encode()).hexdigest(), 16) % 33 == 0 for x in tr.sample_id])
    y = (tr.membership.astype(str) == "member").to_numpy(dtype=np.float32)
    trc = np.asarray(tr.content.astype(str).tolist(), dtype=object)
    TD.update(tr_x=trc[~sel].tolist(), tr_y=y[~sel], se_x=trc[sel].tolist(), se_y=y[sel])
    log(f"target training rows {int((~sel).sum())}, selection rows {int(sel.sum())}")


def target_lora():
    global target_mode
    # a run either takes off by step 1,000 (selection AUC ~0.76) or stays stuck near 0.6 and ends far worse
    # (measured, about 1 in 5 runs): check at the first evaluation and restart with a new seed, up to 3 times
    for attempt in range(4):
        score, info = train_lora(a.target, load_tok(a.target), TD["tr_x"], TD["tr_y"], TD["se_x"], TD["se_y"],
                                 a.target_budget_h * 3600 - (time.time() - T0),
                                 dtype=DTYPE, device=DEVICE, eval_every=1000, log=log, epochs=3, max_len=512,
                                 depth=0.5, rank=128, lr=5e-5, seed=100 * attempt, max_steps=a.smoke_max_steps,
                                 abort_below=None if a.smoke_train_rows else (0.70 if attempt < 3 else None))
        if not info.get("aborted"):
            break
        log(f"target training stuck at the start (attempt {attempt + 1}) -> restarting with seed {100 * (attempt + 1)}")
        del score, info; free()
    comps["target"] = np.asarray(score(texts), np.float64); np.save(f"{work}/target_scores.npy", comps["target"])
    target_mode = ("classifier head on the frozen target" if info.get("head_only")
                   else f"LoRA fine-tuned ({info.get('n_lora')} layers)")
    log(f"target done ({target_mode}): sel AUC {info['best_auc']:.4f} at step {info['best_step']}")
    del score, info; free(); write_out(); safe_resources("target")


def target_head():
    """2nd chance: train only the classifier head on the frozen target (no LoRA, no gradient through the model)."""
    global target_mode
    log("falling back to a classifier head on the frozen target model")
    left = (a.target_budget_h + 2) * 3600 - (time.time() - T0)
    score, info = train_lora(a.target, load_tok(a.target), TD["tr_x"], TD["tr_y"], TD["se_x"], TD["se_y"],
                             min(3 * 3600, max(1800, left)), dtype=DTYPE, device=DEVICE,
                             eval_every=1000, log=log, epochs=1, max_len=512, depth=0.5, lr=1e-4, seed=7,
                             head_only=True, grad_ckpt=False, max_steps=a.smoke_max_steps)
    comps["target"] = np.asarray(score(texts), np.float64); np.save(f"{work}/target_scores.npy", comps["target"])
    target_mode = "classifier head on the frozen target (fallback)"
    log(f"target head fallback done: sel AUC {info['best_auc']:.4f}")
    del score, info; free(); write_out(); safe_resources("target head")


def target_zeroshot():
    """3rd chance: score every file with the UNTRAINED target (mean token loss of the first 512 tokens; lower
    loss = more likely a member), with a small fusion weight."""
    global target_mode
    log("falling back to the untrained target model: per-file loss")
    ztok = load_tok(a.target)
    zm = load_causal(a.target, dtype=DTYPE, low_cpu_mem_usage=True).to(DEVICE).eval()
    z = zero_shot_loss(texts, ztok, zm)
    comps["target_zeroshot"] = z; W["target_zeroshot"] = a.zeroshot_weight
    np.save(f"{work}/target_zeroshot_scores.npy", z)
    target_mode = f"untrained target loss (fallback, fusion weight {a.zeroshot_weight})"
    del zm, ztok; free(); write_out(); safe_resources("target zero-shot")
    log(f"target zero-shot fallback done (fusion weight {a.zeroshot_weight})")


if a.reuse_target:                           # rehearsal restarts only: the real run always trains
    comps["target"] = np.load(a.reuse_target); log("target scores reused from", a.reuse_target); write_out()
else:
    if stage("target training data", target_data):
        if not stage("target stage", target_lora):          # logs "TARGET STAGE FAILED" on error
            stage("target head fallback", target_head)
    if "target" not in comps:
        stage("target zero-shot fallback", target_zeroshot)
    TD.clear()
    if target_mode is None:
        # the membership signal must come from the target model: without it the run fails, and no score is
        # written (the shipped helpers are not run, and an output file from an earlier run is set aside)
        if os.path.exists(a.out):
            os.replace(a.out, a.out + ".stale"); log(f"moved an earlier {a.out} to {a.out}.stale")
        status = dict(exit_code=EXIT["target_unused"], target="NOT USED", helpers=[], components=[],
                      failures=failures, stats=stats)
        try:
            json.dump(status, open(os.path.join(os.path.dirname(os.path.abspath(a.out)), "run_status.json"), "w"), indent=1)
        except Exception:
            pass
        for f in failures:
            log("FAILURE:", f)
        log("RESULT: the target model could not be used (see the FAILURE lines above); no submission written; exit code 2")
        raise SystemExit(EXIT["target_unused"])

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
        sc, hinfo = train_lora(mp, load_tok(mp), ["x"], np.zeros(1, np.float32), ["x"], np.zeros(1), 3600, dtype=DTYPE,
                           device=DEVICE, log=log, init_state=ck["lora_head_state"], skip_train=True, **cfg)
        comps[n] = np.asarray(sc(texts), np.float64); np.save(f"{work}/{n}_scores.npy", comps[n])
        del sc, hinfo, ck
        write_out()
    except Exception as e:                       # one failed helper must not cost the submission
        import traceback; traceback.print_exc(); log(f"HELPER {n} FAILED ({type(e).__name__}); continuing")
        failures.append(f"helper {n}: {type(e).__name__}: {str(e)[:300]}")
        sc = hinfo = ck = None
    try:
        free()
    except Exception:
        pass
    safe_resources(f"helper {n}")

# ---- 4. final file and exit status ----
# 0 = the target model contributed to the scores; 2 = the target model could not be used (the run stops after the
# target stage, no file); 1 = nothing could be scored (only possible with --reuse-target).
helpers_used = [k for k in comps if not k.startswith("target")]
if not comps:                                    # nothing scored: still leave a well-formed file, then fail loudly
    pd.DataFrame({"sample_id": man.sample_id, "membership_score": 0.5}).to_csv(a.out, index=False)
    log("ALL COMPONENTS FAILED: wrote a constant placeholder", a.out, "- see the errors above")
    code = EXIT["nothing"]
else:
    write_out()
    code = EXIT["ok"] if target_mode or a.reuse_target else EXIT["target_unused"]
stats["total_minutes"] = round((time.time() - T0) / 60, 1); stats["package_gib"] = round(pkg_gib, 1)
status = dict(exit_code=code, target=target_mode or ("reused scores" if a.reuse_target else "NOT USED"),
              helpers=helpers_used, components=list(comps), failures=failures, stats=stats)
try:
    json.dump(status, open(os.path.join(os.path.dirname(os.path.abspath(a.out)), "run_status.json"), "w"), indent=1)
except Exception:
    pass
log("final components", list(comps)); log("STATS", json.dumps(stats))
for f in failures:
    log("FAILURE:", f)
log(f"RESULT: target model = {status['target']}; helpers = {helpers_used or 'none'}; exit code {code}")
if code:                                         # (no SystemExit on success: a notebook would show it as an error)
    raise SystemExit(code)
