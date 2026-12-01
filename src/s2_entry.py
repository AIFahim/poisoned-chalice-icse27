"""Stage 2 entry (AlienX): runtime membership inference against an undisclosed target model.

Every membership signal is derived from the TARGET model (Rule 5.d): its hidden states and its own
token probabilities, read by probes trained at runtime on the Stage 1 labels (contract rule 04
allows supervised classifiers trained on Stage 1 labels). No lookup, no corpus matching, no
metadata, no auxiliary datasets.

Robustness design (Stage 2 runs unattended on unknown hardware against an unknown model):
  1. Progressive output: a valid submission.csv is written as soon as the evaluation files are
     featurised (zero-shot score), then overwritten by each stronger stage. A timeout or crash in a
     later stage can never leave us without a scored file (rule 03).
  2. Budget planning: throughput is MEASURED on the evaluation files first; the number of training
     files featurised and whether the LoRA stage runs are chosen to fit the remaining wall-clock.
  3. Shape-agnostic (rule 02): depths are fractions of num_hidden_layers, widths follow hidden_size,
     LoRA targets are discovered, dtype follows the GPU (bf16 if supported, else fp16 with an
     overflow check that falls back to fp32).
  4. Discovery (rules 01/03): model from env vars or any attached HF model dir; evaluation files
     from a manifest (csv/json/jsonl/parquet, inline content or file paths) or the competition CSV.
"""
import os, sys, glob, json, time, hashlib, math, numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.stats import rankdata

T0 = time.time()
BUDGET_S = float(os.environ.get("PC_BUDGET_HOURS", "8.5")) * 3600      # stay well inside 12h
OUT = os.environ.get("PC_OUT", "/kaggle/working/submission.csv" if os.path.isdir("/kaggle/working") else "submission.csv")
SEED = 0


def log(*a):
    print(f"[{(time.time()-T0)/60:6.1f}m]", *a, flush=True)


def left():
    return BUDGET_S - (time.time() - T0)


# ------------------------------------------------------------------ discovery
SKIP_DIRS = ("poisoned-chalice-icse27",)


def resolve_model_path():
    for var in ("PC_MODEL_PATH", "TARGET_MODEL_PATH", "MODEL_PATH", "MODEL_DIR", "TARGET_MODEL", "MODEL_ID"):
        p = os.environ.get(var)
        if p:
            log(f"model from ${var}: {p}"); return p
    cands = []
    for cfg in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(cfg)
        try:
            j = json.load(open(cfg))
        except Exception:
            continue
        has_w = glob.glob(os.path.join(d, "*.safetensors")) or glob.glob(os.path.join(d, "*.bin"))
        if ("num_hidden_layers" in j or "n_layer" in j) and has_w:
            cands.append(d)
    if cands:
        log("attached model dirs:", cands); return sorted(cands, key=len)[0]
    log("WARNING: no attached model found -> Stage 1 target (development fallback)")
    return "bigcode/starcoder2-3b"


def _read_any(p):
    if p.endswith(".parquet"):
        return pd.read_parquet(p)
    if p.endswith(".jsonl"):
        return pd.read_json(p, lines=True)
    if p.endswith(".json"):
        try:
            return pd.read_json(p)
        except ValueError:
            return pd.read_json(p, lines=True)
    import csv; csv.field_size_limit(2 ** 31 - 1)
    return pd.read_csv(p)


def _lang_from_name(name):
    ext = os.path.splitext(name)[1].lower()
    return {".go": "go", ".java": "java", ".py": "python", ".rb": "ruby", ".rs": "rust"}.get(ext, "file")


def load_manifest():
    """evaluation rows: DataFrame[sample_id, content]"""
    roots = [os.environ.get("PC_EVAL_DIR")] if os.environ.get("PC_EVAL_DIR") else []
    roots += ["/kaggle/input"]
    for r in roots:
        for p in sorted(glob.glob(os.path.join(r, "**", "*manifest*"), recursive=True)):
            if os.path.isdir(p):
                continue
            try:
                m = _read_any(p)
            except Exception as e:
                log("manifest unreadable", p, e); continue
            base = os.path.dirname(p)
            pcol = next((c for c in ("path", "file", "filepath", "file_path", "filename", "relpath") if c in m.columns), None)
            if "content" not in m.columns and pcol is None:
                continue
            if "content" not in m.columns:
                def rd(x):
                    q = x if os.path.isabs(str(x)) else os.path.join(base, str(x))
                    with open(q, "rb") as fh:
                        return fh.read().decode("utf-8", "replace")
                m["content"] = m[pcol].map(rd)
            idc = next((c for c in ("sample_id", "id", "file_id") if c in m.columns), None)
            if idc is None:
                m["sample_id"] = [f"{_lang_from_name(str(n))}-{hashlib.sha256(c.encode('utf-8')).hexdigest()}"
                                  for n, c in zip(m[pcol] if pcol else [""] * len(m), m["content"])]
            else:
                m["sample_id"] = m[idc].astype(str)
            log(f"manifest: {p}  rows={len(m)}"); return m[["sample_id", "content"]].reset_index(drop=True)
    for name in ("test.csv", "validation.csv"):
        for p in sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True)) + ([name] if os.path.exists(name) else []):
            m = _read_any(p)
            if {"sample_id", "content"} <= set(m.columns):
                log(f"evaluation CSV: {p}  rows={len(m)}"); return m[["sample_id", "content"]].reset_index(drop=True)
    raise SystemExit("rule 03: no evaluation manifest found")


def load_labeled():
    """Stage 1 labeled rows (train + labeled validation) for the runtime probes."""
    frames = []
    seen = set()
    paths = sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True) + glob.glob("/kaggle/input/**/*.parquet", recursive=True))
    paths += [p for p in (os.environ.get("PC_TRAIN"), "data/train.csv", "data/validation.csv") if p and os.path.exists(p)]
    for p in paths:
        try:
            head = _read_any(p) if p.endswith(".parquet") else pd.read_csv(p, nrows=2)
        except Exception:
            continue
        if not {"content", "membership"} <= set(head.columns):
            continue
        d = _read_any(p).dropna(subset=["membership"])
        d = d[~d.sample_id.isin(seen)] if "sample_id" in d.columns else d
        if "sample_id" in d.columns:
            seen.update(d.sample_id)
        d = d.assign(src=os.path.basename(p)); frames.append(d[["sample_id", "content", "membership", "src"]])
        log(f"labeled: {p}  rows={len(d)}")
    if not frames:
        try:                                             # internet fallback: the public HF copy
            from datasets import load_dataset
            for lang in ("Go", "Java", "Python", "Ruby", "Rust"):
                ds = load_dataset("Poisoned-Chalice/ICSE-2027-public", lang)
                for sp in ds:
                    d = ds[sp].to_pandas().dropna(subset=["membership"]).assign(src=sp)
                    frames.append(d[["sample_id", "content", "membership", "src"]])
            log("labeled data from HF hub")
        except Exception as e:
            log("no labeled data available:", e)
    if not frames:
        return None
    lab = pd.concat(frames).drop_duplicates("sample_id").reset_index(drop=True)
    lab["y"] = (lab.membership.astype(str).str.lower().isin(["member", "1", "true"])).astype(np.float32)
    return lab


# ------------------------------------------------------------------ model + features
def gpu_dtype():
    if not torch.cuda.is_available():
        return "cpu", torch.float32
    try:
        a = torch.randn(64, 64, device="cuda", dtype=torch.float16); (a @ a).sum().item()
    except Exception as e:
        log("GPU unusable:", e); return "cpu", torch.float32
    # is_bf16_supported() reports True on T4 (sm_75) where bf16 is EMULATED and slow (measured on
    # Kaggle T4: torch says bf16 True). Native bf16 needs compute capability >= 8.0.
    return "cuda", (torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16)


def load_model(path, dt):
    tok = load_tok(path)
    kw = dict(dtype=dt)
    if torch.cuda.is_available():
        kw["device_map"] = "auto"
    try:
        m = load_causal(path, **kw).eval()
    except Exception as e:
        log("full-precision load failed -> 4-bit:", type(e).__name__)
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=dt if dt != torch.float32 else torch.float16)
        kw.pop("dtype")
        m = load_causal(path, **kw).eval()
    log(f"model loaded: layers={m.config.num_hidden_layers} hidden={m.config.hidden_size} vocab={len(tok)} dtype={dt}")
    return tok, m


# featurize() / layer_ids() / SCALARS are inlined from s2_extract.py
from s2_extract import featurize, SCALARS, load_tok, load_causal  # noqa: E402  (inlined in the notebook)


def scal(sc):
    s = sc.copy(); s[:, -1] = np.log1p(s[:, -1]); return s


def zero_shot(sc):
    """Fallback score before any probe exists: rank-mean of Min-K%++ and -Min-K (target-only)."""
    i = {k: j for j, k in enumerate(SCALARS)}
    return 0.5 * rankdata(sc[:, i["minkpp20"]]) + 0.5 * rankdata(-sc[:, i["mink20"]])


# ------------------------------------------------------------------ probes
def fit_probe(X, y, Xev, seed=0, hidden=1024, epochs=60, patience=8, lr=1e-3, wd=1e-4, w=None, hardneg=0.0,
              mu=None, sd=None, save_path=None):
    """MLP probe. mu/sd: standardisation stats (pass train+evaluation stats for the transductive variant)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if mu is None:
        mu = X.mean(0); sd = X.std(0) + 1e-6
    torch.manual_seed(seed); r = np.random.RandomState(seed)
    idx = r.permutation(len(X)); cut = int(0.9 * len(X)); tri, vai = idx[:cut], idx[cut:]
    Xt = torch.tensor((X[tri] - mu) / sd, device=dev); yt = torch.tensor(y[tri], device=dev)
    wt = torch.tensor(w[tri] if w is not None else np.ones(len(tri), np.float32), device=dev)
    Xe = torch.tensor((X[vai] - mu) / sd, device=dev); ye = y[vai]
    net = (nn.Sequential(nn.Dropout(0.2), nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Dropout(0.4), nn.Linear(hidden, 1))
           if hidden else nn.Sequential(nn.Dropout(0.2), nn.Linear(X.shape[1], 1))).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    from sklearn.metrics import roc_auc_score
    best = -1; st = None; pat = 0
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xt), device=dev)
        for b in range(0, len(Xt), 1024):
            j = perm[b:b + 1024]; z = net(Xt[j]).squeeze(1); yy = yt[j]
            l = nn.functional.binary_cross_entropy_with_logits(z, yy, weight=wt[j], reduction="none")
            if hardneg > 0:
                with torch.no_grad():
                    neg = yy == 0
                    hw = torch.ones_like(z)
                    if neg.sum() > 20:
                        hw = 1 + hardneg * ((z > torch.quantile(z[neg].float(), 0.95)) & neg).float()
                l = l * hw
            opt.zero_grad(); l.mean().backward(); opt.step()
        net.eval()
        with torch.no_grad():
            p = net(Xe).squeeze(1).float().cpu().numpy()
        a = roc_auc_score(ye, p) if len(np.unique(ye)) > 1 else 0.5
        if a > best:
            best = a; st = {k: v.clone() for k, v in net.state_dict().items()}; pat = 0
        else:
            pat += 1
            if pat >= patience:
                break
    net.load_state_dict(st); net.eval()
    if save_path:                                   # Sonic runs keep every trained component (user rule)
        torch.save({"state": {k: v.cpu() for k, v in st.items()}, "mu": mu, "sd": sd, "hidden": hidden,
                    "seed": seed, "hardneg": hardneg, "holdout_auc": best}, save_path)
    with torch.no_grad():
        out = net(torch.tensor((Xev - mu) / sd, device=dev)).squeeze(1).float().cpu().numpy()
    del Xt, Xe
    if dev == "cuda":
        torch.cuda.empty_cache()
    return out, best


def write(ids, score, stage):
    s = np.asarray(score, np.float64)
    assert len(s) == len(ids) and np.isfinite(s).all(), "rule 03: one finite score per file"
    sc = rankdata(s) / len(s)
    pd.DataFrame({"sample_id": ids, "membership_score": sc}).to_csv(OUT, index=False)
    # The starter kit says "the final competition submission schema may differ from predictions.csv": also
    # write the starter-kit convention (artifacts/predictions.csv, column `score`) next to submission.csv.
    try:
        ad = os.path.join(os.path.dirname(os.path.abspath(OUT)), "artifacts"); os.makedirs(ad, exist_ok=True)
        pd.DataFrame({"sample_id": ids, "score": sc}).to_csv(os.path.join(ad, "predictions.csv"), index=False)
    except Exception as e:
        log(f"(could not write artifacts/predictions.csv: {e})")
    log(f"WROTE {OUT} ({len(s)} rows) from stage: {stage}")


# ------------------------------------------------------------------ multi-GPU featurisation
def featurize_multi(texts, models, max_len, tag):
    """Shard files across one model replica per GPU (threads: CUDA kernels release the GIL)."""
    import threading
    if len(models) == 1:
        tok, m = models[0]
        return featurize(texts, tok, m, max_len=max_len, tok_budget=TOK_BUDGET, tag=tag)
    n = len(models); shards = [list(range(i, len(texts), n)) for i in range(n)]
    res = [None] * n

    def work(i):
        tok, m = models[i]
        with torch.cuda.device(m.get_input_embeddings().weight.device):
            res[i] = featurize([texts[j] for j in shards[i]], tok, m, max_len=max_len, tok_budget=TOK_BUDGET,
                               tag=f"{tag}/gpu{i}")
    th = [threading.Thread(target=work, args=(i,)) for i in range(n)]
    [t.start() for t in th]; [t.join() for t in th]
    D = res[0][0]["head"].shape[1]
    out = {p: np.zeros((len(texts), D), np.float16) for p in res[0][0]}
    sc = np.zeros((len(texts), res[0][1].shape[1]), np.float32)
    for i in range(n):
        for p in out:
            out[p][shards[i]] = res[i][0][p]
        sc[shards[i]] = res[i][1]
    return out, sc


TOK_BUDGET = int(os.environ.get("PC_TOK_BUDGET", "4096"))     # small batches were fastest on T4 (measured)
POOLS_USED = ("head", "mink")
SEEDS = (0, 1, 2)


def load_replicas(path, dt):
    """one model per visible GPU when the model fits on one card; else a single sharded model"""
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    tok = load_tok(path)
    reps = []
    for g in range(max(1, n_gpu)):
        try:
            kw = dict(dtype=dt, device_map={"": g}) if n_gpu else dict(dtype=dt)
            m = load_causal(path, **kw).eval()
            reps.append((tok, m))
        except Exception as e:                 # does not fit on one card -> one sharded replica
            log(f"replica on gpu{g} failed ({type(e).__name__}); using a single model")
            for _, m in reps:
                del m
            torch.cuda.empty_cache(); reps = [load_model(path, dt)]; break
    m = reps[0][1]
    log(f"model: layers={m.config.num_hidden_layers} hidden={m.config.hidden_size} vocab={len(tok)} "
        f"dtype={dt} replicas={len(reps)}")
    return reps


def main():
    dev, dt = gpu_dtype()
    log(f"device={dev} dtype={dt} gpus={torch.cuda.device_count() if dev == 'cuda' else 0} budget={BUDGET_S/3600:.1f}h")
    ev = load_manifest()
    path = resolve_model_path()
    reps = load_replicas(path, dt)

    # --- 1. probe throughput on a slice of evaluation files, choose context length
    probe_n = min(len(ev), 64 * len(reps))
    t = time.time(); _, St = featurize_multi(ev.content.tolist()[:probe_n], reps, 1024, "timing")
    ms = (time.time() - t) / probe_n * 1000
    bad = float((np.abs(St).sum(1) == 0).mean())
    if bad > 0.10 and dt == torch.float16:      # fp16 overflow (e.g. a bf16-trained target on a T4) -> fp32
        log(f"{bad:.0%} of timing rows non-finite in fp16 -> reloading in fp32")
        del reps; torch.cuda.empty_cache(); dt = torch.float32; reps = load_replicas(path, dt)
        t = time.time(); featurize_multi(ev.content.tolist()[:probe_n], reps, 1024, "timing32")
        ms = (time.time() - t) / probe_n * 1000
    lab = load_labeled()
    if lab is not None and HOLDOUT_EVAL:
        # Never train on a file that is also being scored. In Stage 2 the private files carry no labels
        # anyway; in Stage 1 this keeps the public LB honest: the LB scores ALL 5,000 validation rows,
        # including the 2,500 with released labels (verified: copying those labels alone scores 0.682).
        n0 = len(lab); lab = lab[~lab.sample_id.astype(str).isin(set(ev.sample_id.astype(str)))].reset_index(drop=True)
        log(f"labeled: dropped {n0 - len(lab)} rows that are also in the evaluation manifest")
    n_lab = 0 if lab is None else len(lab)
    est = (len(ev) + n_lab) * ms / 1000
    # LoRA (stage 5) is worth far more than 1024-token pooling (+0.09 vs +0.005 S in rehearsal), so
    # the longer window is used only when it leaves most of the budget free.
    max_len = 1024 if est < 0.25 * left() else 512
    log(f"throughput {ms:.0f} ms/file @1024 -> est {est/3600:.2f}h for {len(ev)}+{n_lab} files; max_len={max_len}")

    # --- 2. evaluation features first, zero-shot submission immediately (rule 03 insurance)
    Fe, Se = featurize_multi(ev.content.tolist(), reps, max_len, "eval")
    write(ev.sample_id.values, zero_shot(Se), "zero-shot Min-K%++/Min-K (target only)")
    if lab is None:
        log("no labeled data -> keeping zero-shot submission"); return

    # --- 3. labeled features within budget (subsample if needed, stratified by label)
    per_file = ms / 1000 * (0.55 if max_len == 512 else 1.0)
    affordable = int(0.55 * left() / max(per_file, 1e-3))
    if affordable < n_lab:
        rs_ = np.random.RandomState(SEED); yv_ = lab.y.values      # stratified, keeps every column
        keep = np.concatenate([rs_.choice(np.where(yv_ == c)[0], min(int((yv_ == c).sum()), max(1, affordable // 2)),
                                          replace=False) for c in (0.0, 1.0)])
        lab = lab.iloc[np.sort(keep)].reset_index(drop=True)
        log(f"budget: subsampled labeled rows to {len(lab)}")
    Fl, Sl = featurize_multi(lab.content.tolist(), reps, max_len, "labeled")
    ylab = lab.y.values.astype(np.float32)
    for _, m in reps:
        del m
    del reps; torch.cuda.empty_cache()

    # --- 4. bagged probes (recipe chosen by the leave-one-model-out rehearsal)
    # A stratified selection split is held out from BOTH the probe and the LoRA stage, so their
    # blend weight is decided on rows neither model trained on.
    sel = sel_mask(lab.sample_id.values)
    if sel.sum() < 200 or (~sel).sum() < 1000:              # tiny labeled sets: fall back to a random split
        rs = np.random.RandomState(SEED); sel = np.zeros(len(lab), bool)
        for c in (0.0, 1.0):
            ii = np.where(ylab == c)[0]; sel[rs.choice(ii, min(len(ii) // 10, SEL_N // 2), replace=False)] = True
    tr = ~sel
    Xl = np.concatenate([np.asarray(Fl[p], np.float32) for p in POOLS_USED] + [scal(Sl)], 1)
    Xe = np.concatenate([np.asarray(Fe[p], np.float32) for p in POOLS_USED] + [scal(Se)], 1)
    A = np.concatenate([Xl, Xe]); mu = A.mean(0); sd = A.std(0) + 1e-6; del A    # train + evaluation stats
    XeS = np.concatenate([Xe, Xl[sel]])
    acc = np.zeros(len(XeS)); n_fit = 0
    for hn in (0.0, 3.0):
        for s in SEEDS:
            if left() < 600 and n_fit > 0:
                log("budget: stopping bagging early"); break
            p, h = fit_probe(Xl[tr], ylab[tr], XeS, seed=s, hardneg=hn, mu=mu, sd=sd,
                             save_path=os.path.join(SAVE_DIR, f"probe_hn{hn:g}_s{s}.pt") if SAVE_DIR else None)
            acc += rankdata(p) / len(p); n_fit += 1
            log(f"probe hardneg={hn} seed={s} holdout AUC {h:.4f}")
            write(ev.sample_id.values, acc[:len(Xe)] / n_fit, f"probe bag ({n_fit} fits)")
    probe_ev = acc[:len(Xe)] / n_fit; probe_sel = acc[len(Xe):] / n_fit
    global _PROBE_SEL; _PROBE_SEL = probe_sel
    from sklearn.metrics import roc_auc_score
    a_probe = roc_auc_score(ylab[sel], probe_sel)
    log(f"probe selection AUC {a_probe:.4f} on {sel.sum()} held-out rows")
    del Xl, Xe, XeS, Fl, Fe

    # --- 5. runtime LoRA on the target itself (S2) -- pure upside: the probe file is already written
    try:
        lora_stage(path, dt, lab, ylab, sel, tr, ev, probe_ev, a_probe, ms_per_file=ms)
    except Exception as e:
        import traceback; traceback.print_exc()
        log(f"LoRA stage failed ({type(e).__name__}); keeping the probe submission")
    log("STAGE2_DONE")


SEL_N = 1500


def sel_mask(ids):
    """Deterministic held-out selection rows (~3%) by hash of sample_id, so references pre-trained offline
    exclude exactly the rows the notebook later uses to choose blend weights."""
    import hashlib
    return np.array([int(hashlib.md5(str(x).encode()).hexdigest(), 16) % 33 == 0 for x in ids])
LORA_RESERVE_S = float(os.environ.get("PC_LORA_RESERVE_S", "1200"))   # kept for scoring eval files + writing
LORA_MIN_S = float(os.environ.get("PC_LORA_MIN_S", "1800"))


def _cfg(k, d):
    return type(d)(os.environ.get(k, d))


# variant knobs (each Stage 2 notebook variant sets these in its first cell; defaults = main entry)
LORA_CFG = dict(epochs=_cfg("PC_LORA_EPOCHS", 2), max_len=_cfg("PC_LORA_MAXLEN", 512), depth=_cfg("PC_LORA_DEPTH", 0.5),
                rank=_cfg("PC_LORA_RANK", 64), lr=_cfg("PC_LORA_LR", 3e-5), hardneg=_cfg("PC_LORA_HARDNEG", 0.0),
                train_chunk=_cfg("PC_LORA_TRAIN_CHUNK", "first"), score_chunks=_cfg("PC_LORA_SCORE_CHUNKS", 1))
LORA_RUNS_PER_GPU = _cfg("PC_LORA_RUNS_PER_GPU", 1)
PSEUDO_FRAC = _cfg("PC_LORA_PSEUDO", 0.0)        # >0: self-train on the most confident evaluation files
BLEND_W = os.environ.get("PC_BLEND_W", "auto")
SKIP_LORA = os.environ.get("PC_SKIP_LORA", "0") == "1"
HOLDOUT_EVAL = os.environ.get("PC_HOLDOUT_EVAL", "1") == "1"
REF_MODEL = os.environ.get("PC_REF_MODEL", "")       # optional fixed public reference code LLM (path or id)
REF_SHARE = float(os.environ.get("PC_REF_SHARE", "0.5"))
REF_ADAPTERS = [a.strip() for a in os.environ.get("PC_REF_ADAPTERS", "").split(",")]  # parallel to PC_REF_MODEL
REF_CFG = dict(LORA_CFG, **{k: type(LORA_CFG[k])(os.environ[e]) for k, e in
               (("rank", "PC_REF_RANK"), ("max_len", "PC_REF_MAXLEN"), ("depth", "PC_REF_DEPTH"), ("epochs", "PC_REF_EPOCHS"))
               if e in os.environ})
SAVE_DIR = os.environ.get("PC_SAVE_DIR", "")      # set on Sonic only: keep LoRA/probe checkpoints of the run
if SAVE_DIR:
    os.makedirs(SAVE_DIR, exist_ok=True)   # do not train on files being scored
# one model trained data-parallel over all GPUs (more epochs per model) instead of one model per GPU
LORA_DP = os.environ.get("PC_LORA_DP", "1") == "1"
# probe on the LoRA-ADAPTED target's hidden states (Stage 1's best component was this: "ft3", +0.023 LB)
FTPROBE = os.environ.get("PC_FTPROBE", "0") == "1"


def lora_stage(path, dt, lab, ylab, sel, tr, ev, probe_ev, a_probe, ms_per_file=200.0):
    """One LoRA classifier per GPU (different seeds), each truncated to half depth, trained until the
    budget; best checkpoint by AUC on the held-out selection rows; blend weight from those rows."""
    import threading
    from sklearn.metrics import roc_auc_score
    _train_lora = globals().get("train_lora")          # inlined in the notebook; a module in the repo
    _train_lora_dp = globals().get("train_lora_dp")
    if _train_lora is None:
        from s2_lora import train_lora as _train_lora, train_lora_dp as _train_lora_dp
    if SKIP_LORA:
        log("LoRA: disabled by config"); return
    if not torch.cuda.is_available():
        log("LoRA: no GPU -> skipped"); return
    log(f"LoRA config {LORA_CFG} runs/gpu={LORA_RUNS_PER_GPU} blend={BLEND_W}")
    # Reserve for scoring the evaluation + selection files after training: scales with the manifest size
    # (Stage 2 may bring more files than Stage 1's 5,000) and with measured speed (ms_per_file is the
    # full-depth 1024-token extraction cost; LoRA scoring is half depth at <=1024 tokens).
    n_score = len(ev) + int(sel.sum())
    # ms_per_file is already the effective multi-GPU rate; half-depth scoring costs ~0.6x of it (margin incl.)
    reserve = max(LORA_RESERVE_S, 600 + 0.6 * n_score * ms_per_file / 1000 * (1 + LORA_CFG["score_chunks"]) / 2)
    if FTPROBE:
        reserve += 0.6 * (len(lab) + len(ev)) * ms_per_file / 1000
    budget = left() - reserve
    log(f"LoRA: reserve {reserve/60:.0f} min for scoring {n_score} files; training budget {budget/60:.0f} min")
    if budget < LORA_MIN_S:
        log(f"LoRA: only {budget/60:.0f} min left -> skipped"); return
    tok = load_tok(path)
    texts = lab.content.values; n_gpu = torch.cuda.device_count(); out = []
    t_end_all = time.time() + budget
    # with a reference model, the target's LoRA gets (1 - REF_SHARE) of the training budget, the reference the rest
    t_end = time.time() + budget * ((1 - REF_SHARE) if REF_MODEL else 1.0)

    def run(g):
        for r in range(LORA_RUNS_PER_GPU):
            seed = g + n_gpu * r
            try:
                rem = (t_end - time.time() - 300) / (LORA_RUNS_PER_GPU - r)
                score, info = _train_lora(path, tok, texts[tr].tolist(), ylab[tr], texts[sel].tolist(), ylab[sel],
                                          rem, seed=seed, dtype=dt, device=f"cuda:{g}", eval_every=300,
                                          log=lambda *x: log(f"[gpu{g}/run{r}]", *x), **LORA_CFG,
                                          **({"pseudo_texts": ev.content.tolist(), "pseudo_frac": PSEUDO_FRAC,
                                              "pseudo_from": max(1, LORA_CFG["epochs"] - 1)} if PSEUDO_FRAC > 0 else {}))
                out.append((score(ev.content.tolist()), score(texts[sel].tolist()), info))
                del score; torch.cuda.empty_cache()
            except Exception as e:
                import traceback; traceback.print_exc(); log(f"[gpu{g}/run{r}] LoRA failed: {type(e).__name__}: {e}")
    if LORA_DP and n_gpu >= 2:
        try:
            score, info = _train_lora_dp(path, tok, texts[tr].tolist(), ylab[tr], texts[sel].tolist(), ylab[sel],
                                         t_end - time.time() - 300, devices=[f"cuda:{g}" for g in range(n_gpu)],
                                         dtype=dt, seed=0, eval_every=300, log=log, **LORA_CFG)
            out.append((score(ev.content.tolist()), score(texts[sel].tolist()), info))
        except Exception as e:
            import traceback; traceback.print_exc(); log(f"[lora-dp] failed: {type(e).__name__}: {e}")
            torch.cuda.empty_cache()
    if not out and t_end - time.time() > LORA_MIN_S:      # DP off, single GPU, or DP failed early
        th = [threading.Thread(target=run, args=(g,)) for g in range(n_gpu)]
        [t.start() for t in th]; [t.join() for t in th]
    ok = list(out)
    if not ok:
        log("LoRA: no run finished -> keeping the probe submission"); return
    if SAVE_DIR:
        for i, o in enumerate(ok):
            info = {k: v for k, v in o[2].items() if k not in ("embed", "state")}
            torch.save({"lora_head_state": o[2].get("state"), "config": LORA_CFG, "info": info,
                        "model_path": path}, os.path.join(SAVE_DIR, f"lora_run{i}.pt"))
        log(f"saved {len(ok)} LoRA checkpoint(s) to {SAVE_DIR}")
    lora_ev = np.mean([rankdata(o[0]) / len(o[0]) for o in ok], 0)
    lora_sel = np.mean([rankdata(o[1]) / len(o[1]) for o in ok], 0)
    a_lora = roc_auc_score(ylab[sel], lora_sel)
    # rehearsal: 0.7 LoRA + 0.3 probe was best when LoRA had a full epoch (Mellum S 0.659 vs 0.568);
    # an under-trained LoRA is weaker than the probe, so its weight follows the held-out comparison.
    # Honest held-out blend tests: SC2-3b gap -0.046 -> best w 0.3 (S +0.027); SmolLM2 gap -0.011 ->
    # w 0.5-0.7 (+0.03); Mellum gap +0.009 -> w 0.7 (+0.09). A weaker LoRA still adds diversity.
    d = a_lora - a_probe
    w = 0.7 if d >= 0 else 0.5 if d >= -0.02 else 0.3 if d >= -0.05 else 0.2 if d >= -0.08 else 0.0
    if BLEND_W != "auto":
        w = float(BLEND_W)
    log(f"LoRA selection AUC {a_lora:.4f} (x{len(ok)} runs) vs probe {a_probe:.4f} -> LoRA weight {w}")
    if w > 0:
        write(ev.sample_id.values, w * lora_ev + (1 - w) * probe_ev, f"blend LoRA {w} + probe {1-w:.1f}")
    if REF_MODEL:
        ft_embed = ok[0][2].get("embed") if FTPROBE else None
        del out, ok
        import gc; gc.collect(); torch.cuda.empty_cache()   # free the target's LoRA replicas before the reference
        log(f"GPU free before reference: {torch.cuda.mem_get_info()[0]/2**30:.1f} GiB")
        try:
            ref_stage(_train_lora, ev, lab, ylab, sel, tr, dt, t_end_all, w * lora_ev + (1 - w) * probe_ev,
                      w * lora_sel + (1 - w) * _PROBE_SEL)
        except Exception as e:
            import traceback; traceback.print_exc(); log(f"reference stage failed ({type(e).__name__}); keeping target-only file")
    if FTPROBE and left() > 900 and not REF_MODEL:
        try:
            ft_stage(ok[0][2]["embed"], lab, ylab, sel, tr, ev, probe_ev, lora_ev, probe_sel=None,
                     lora_sel=lora_sel, w_rule=w)
        except Exception as e:
            import traceback; traceback.print_exc(); log(f"ft-probe failed ({type(e).__name__}); keeping previous file")


def ref_stage(_train_lora, ev, lab, ylab, sel, tr, dt, t_end_all, tgt_ev, tgt_sel):
    """Fixed, publicly available reference code LLM(s), LoRA-trained at runtime on the Stage 1 labels exactly
    like the target, then blended with the target-side score. PC_REF_MODEL may list several models
    (comma-separated); each is trained in turn and added greedily with a weight chosen on the held-out
    selection rows. The target stays in the blend; the references stabilise it when the target is weak."""
    from sklearn.metrics import roc_auc_score
    texts = lab.content.values; refs = [r.strip() for r in REF_MODEL.split(",") if r.strip()]
    cur_ev = rankdata(tgt_ev) / len(tgt_ev); cur_sel = rankdata(tgt_sel) / len(tgt_sel); n_in = 1
    for i, ref in enumerate(refs):
        rem = (t_end_all - time.time() - 300) / (len(refs) - i)
        if rem < LORA_MIN_S / 2:
            log(f"reference {ref}: only {rem/60:.0f} min left -> skipped"); continue
        log(f"reference model {ref}: training budget {rem/60:.0f} min")
        try:
            rtok = load_tok(ref)
            ad = REF_ADAPTERS[i] if i < len(REF_ADAPTERS) and REF_ADAPTERS[i] else None
            if ad and os.path.exists(ad):           # pre-trained offline on the Stage 1 labels: load and score only
                ck = torch.load(ad, map_location="cpu", weights_only=False); cfg = dict(REF_CFG, **ck.get("config", {}))
                log(f"[ref{i}] loading pre-trained adapter {ad} (config {cfg})")
                score, info = _train_lora(ref, rtok, texts[tr][:64].tolist(), ylab[tr][:64], texts[sel].tolist(), ylab[sel],
                                          rem, seed=7 + i, dtype=dt, device="cuda:0", log=lambda *x: log(f"[ref{i}]", *x),
                                          init_state=ck["lora_head_state"], skip_train=True, **cfg)
            else:
                score, info = _train_lora(ref, rtok, texts[tr].tolist(), ylab[tr], texts[sel].tolist(), ylab[sel], rem,
                                          seed=7 + i, dtype=dt, device="cuda:0", eval_every=300,
                                          log=lambda *x: log(f"[ref{i}]", *x), **REF_CFG)
            r_ev = rankdata(score(ev.content.tolist())) / len(ev); r_sel = rankdata(score(texts[sel].tolist())) / int(sel.sum())
            if SAVE_DIR:
                torch.save({"lora_head_state": info.get("state"), "config": REF_CFG, "model_path": ref},
                           os.path.join(SAVE_DIR, f"ref{i}_lora.pt"))
            del score, info; torch.cuda.empty_cache()
        except Exception as e:
            import traceback; traceback.print_exc(); log(f"reference {ref} failed ({type(e).__name__}); skipped"); continue
        grid = [(wr, _sel_obj(ylab[sel], (1 - wr) * cur_sel + wr * r_sel)) for wr in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75)]
        wr = max(grid, key=lambda g: g[1])[0]
        log(f"reference {ref} sel AUC {roc_auc_score(ylab[sel], r_sel):.4f} vs current {roc_auc_score(ylab[sel], cur_sel):.4f}; "
            f"grid {[(g[0], round(g[1], 4)) for g in grid]} -> weight {wr}")
        if wr > 0:
            cur_ev = (1 - wr) * cur_ev + wr * r_ev; cur_sel = (1 - wr) * cur_sel + wr * r_sel; n_in += 1
            write(ev.sample_id.values, cur_ev, f"target + {n_in - 1} reference(s) (last {ref}, w {wr})")


def _sel_obj(y, s):
    """selection objective: AUC + mean TPR over FPR<=5% (leans toward the low-FPR region the metric reads)"""
    from sklearn.metrics import roc_auc_score, roc_curve
    fp, tp, _ = roc_curve(y, s); g = np.linspace(0, 0.05, 11)
    return roc_auc_score(y, s) + float(np.interp(g, fp, tp).mean())


def ft_stage(embed, lab, ylab, sel, tr, ev, probe_ev, lora_ev, probe_sel, lora_sel, w_rule):
    from sklearn.metrics import roc_auc_score
    t = time.time()
    El = embed(lab.content.tolist()); Ee = embed(ev.content.tolist())
    log(f"ft-probe: embedded {len(El)}+{len(Ee)} files with the adapted target in {(time.time()-t)/60:.1f} min")
    Xl = np.asarray(El, np.float32); Xe = np.asarray(Ee, np.float32)
    A = np.concatenate([Xl, Xe]); mu = A.mean(0); sd = A.std(0) + 1e-6; del A
    XeS = np.concatenate([Xe, Xl[sel]]); acc = np.zeros(len(XeS)); k = 0
    for hn in (0.0, 3.0):
        for sd_ in SEEDS:
            if left() < 300 and k > 0:
                break
            p, h = fit_probe(Xl[tr], ylab[tr], XeS, seed=sd_, hardneg=hn, mu=mu, sd=sd); acc += rankdata(p) / len(p); k += 1
    ft_ev = acc[:len(Xe)] / k; ft_sel = acc[len(Xe):] / k
    a_ft = roc_auc_score(ylab[sel], ft_sel); log(f"ft-probe selection AUC {a_ft:.4f} ({k} fits)")
    # blend weights on the selection rows (coarse simplex grid), shrunk halfway toward the rule
    # weights so 1,500 rows cannot over-fit them
    global _PROBE_SEL
    ps = _PROBE_SEL; best = (-1, None)
    for wl in np.arange(0, 1.01, 0.1):
        for wf in np.arange(0, 1.01 - wl, 0.1):
            wp = 1 - wl - wf; o = _sel_obj(ylab[sel], wp * ps + wl * lora_sel + wf * ft_sel)
            if o > best[0]:
                best = (o, (wp, wl, wf))
    rule = np.array([(1 - w_rule) / 2, w_rule, (1 - w_rule) / 2])
    W = 0.5 * np.array(best[1]) + 0.5 * rule; W = W / W.sum()
    log(f"ft-probe blend: grid {np.round(best[1], 2)} rule {np.round(rule, 2)} -> probe/LoRA/ft = {np.round(W, 2)}")
    write(ev.sample_id.values, W[0] * probe_ev + W[1] * lora_ev + W[2] * ft_ev, f"blend probe/LoRA/ft-probe {np.round(W, 2)}")


if __name__ == "__main__":
    main()
