"""Target-only Stage-2 attack on Kaggle (2x T4): SERSEM-style layer probes + loss-curve, attention, ReCaLL,
renaming and LoRA-gradient (GDS) features, all from the TARGET model; labels only from train.csv.

Splits of a 16,000-row stratified sample of train.csv: 70% fit, 15% "es" (early stopping and layer selection),
15% "st" (blend weight). The 2,500 revealed validation rows are only REPORTED, never used for any choice.
Writes /kaggle/working/submission.csv (sample_id, membership_score) for all validation rows.
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less fragmentation on 15 GB T4s
import re, sys, json, glob, time, shutil, subprocess, numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.ensemble import HistGradientBoostingClassifier

T0 = time.time(); log = lambda *x: print(f"[{(time.time()-T0)/60:6.1f}m]", *x, flush=True)
W = "/tmp/s5"; os.makedirs(W, exist_ok=True)
MD = "/kaggle/working/methods"; os.makedirs(MD, exist_ok=True)         # per-method submission files
find = lambda pat: sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True))[0]
N_TRAIN = int(os.environ.get("S5_NTRAIN", 16000)); SEED = 0

# ---- data ----
tr = pd.read_csv(find("train.csv")).dropna(subset=["membership"]); va = pd.read_csv(find("validation_with_baseline_predictions.csv"))
if os.environ.get("S5_SMOKE"):                                           # quick end-to-end check on a few files
    va = va.head(300).copy()
for d in (tr, va):
    d["content"] = d.content.fillna("").astype(str); d["lang"] = d.sample_id.str.split("-").str[0]
sub = pd.concat([g.sample(n=N_TRAIN // 10, random_state=SEED) for _, g in tr.groupby(["lang", "membership"])])
rest = tr.drop(sub.index)
PRE = {l: "\n".join(rest[(rest.lang == l) & (rest.membership == "non-member")].sample(4, random_state=SEED).content.str[:600])
       for l in tr.lang.unique()}                                         # ReCaLL prefixes: known NON-members from train.csv
json.dump(PRE, open(f"{W}/prefixes.json", "w"))
files = pd.concat([sub[["sample_id", "content", "lang"]], va[["sample_id", "content", "lang"]]], ignore_index=True)
files.to_parquet(f"{W}/files.parquet"); log(f"files: {len(sub)} train sample + {len(va)} validation")

# ---- target model (the Stage-1 target, public weights; the only model used) ----
from huggingface_hub import snapshot_download
MODEL = os.environ.get("MODEL_PATH") or snapshot_download("bigcode/starcoder2-3b", cache_dir="/tmp/hf",
                                                          allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*"])
log("target", MODEL)

# ---- features: one worker per GPU (or reuse an earlier run's saved features: S5_FEATURES=1) ----
ng = max(1, torch.cuda.device_count()); procs = []
if os.environ.get("S5_FEATURES"):
    src_dir = os.path.dirname(find("shard0_scal.npy"))
    ng = len(glob.glob(f"{src_dir}/shard*_scal.npy"))
    old_ids = np.concatenate([np.load(f"{src_dir}/shard{k}_ids.npy") for k in range(ng)])
    assert set(old_ids) == set(files.sample_id), "saved features were made from a different file sample"
    for f in glob.glob(f"{src_dir}/shard*.npy"):              # copy, not link: random reads from /kaggle/input are slow
        shutil.copy(f, f"{W}/{os.path.basename(f)}")
    log(f"reusing features from {src_dir} ({ng} shards)")
for k in (range(ng) if not os.environ.get("S5_FEATURES") else []):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(k))
    procs.append(subprocess.Popen([sys.executable, "/tmp/s5_worker.py", "--model", MODEL, "--files", f"{W}/files.parquet",
                                   "--prefixes", f"{W}/prefixes.json", "--shard", str(k), "--nshards", str(ng), "--out", W],
                                  env=env, stdout=open(f"{W}/w{k}.log", "w"), stderr=subprocess.STDOUT))
while any(p.poll() is None for p in procs):
    time.sleep(600)
    log("workers:", " | ".join(open(f"{W}/w{k}.log").read().strip().splitlines()[-1][:120] for k in range(ng)))
for k, p in enumerate(procs):
    if p.returncode != 0:
        print(open(f"{W}/w{k}.log").read()[-4000:]); raise SystemExit(f"worker {k} failed")

if not os.environ.get("S5_FEATURES"):
    FD = "/kaggle/working/features"; os.makedirs(FD, exist_ok=True)   # keep features: re-blend later without a GPU
    for f in glob.glob(f"{W}/shard*.npy") + [f"{W}/files.parquet", f"{W}/prefixes.json"]:
        shutil.copy(f, FD)
ids = np.concatenate([np.load(f"{W}/shard{k}_ids.npy") for k in range(ng)])
pos = pd.Series(np.arange(len(ids)), index=ids)[files.sample_id].values          # back to files order
SCAL = np.concatenate([np.load(f"{W}/shard{k}_scal.npy") for k in range(ng)])[pos]
GDS = np.concatenate([np.load(f"{W}/shard{k}_gds.npy") for k in range(ng)])[pos]
POOLS = [np.load(f"{W}/shard{k}_pool.npy", mmap_mode="r") for k in range(ng)]
sizes = np.cumsum([0] + [len(p) for p in POOLS])
nL = POOLS[0].shape[2]; log(f"features: scalars {SCAL.shape[1]}, GDS {GDS.shape[1]}, pools 3 x {nL} layers x {POOLS[0].shape[3]}")


def pool_rows(rows, pl, layer):
    """pooled vectors for global rows (files order), assembled across shard files"""
    g = pos[rows]; out = np.zeros((len(rows), POOLS[0].shape[3]), np.float32)
    for k in range(ng):
        m = (g >= sizes[k]) & (g < sizes[k + 1])
        out[m] = POOLS[k][g[m] - sizes[k], pl, layer]
    return out


# ---- splits ----
nT = len(sub); y_all = np.r_[(sub.membership == "member").values.astype(int), np.zeros(len(va), int)]
rng = np.random.RandomState(SEED); perm = rng.permutation(nT)
FIT, ES, ST = perm[:int(.7 * nT)], perm[int(.7 * nT):int(.85 * nT)], perm[int(.85 * nT):]
VAL = np.arange(nT, nT + len(va)); L = va.membership.notna().values; yv = (va.membership[L] == "member").values.astype(int)
lang_v = va.lang.values
# the competition's reference attacks, given as True/False membership calls per validation file
REF = {c: va[c].astype(str).str.lower().isin(["true", "1", "1.0", "member"]).values[L].astype(float)
       for c in ("sersem_membership", "calibrated_probs_membership") if c in va}


def report(name, s):
    """honest metrics on the revealed rows; novelty = members caught at 1% FPR, each weighted by (1 - k/K), where k of
    the K reference attacks (SERSEM, CalibratedProbs True/False columns of the competition file) also flag it"""
    sL = s[VAL][L]; a = roc_auc_score(yv, sL); fp, tp, _ = roc_curve(yv, sL); tpr = tp[fp <= .01].max()
    hit = sL > np.quantile(sL[yv == 0], .99)
    k = sum(r.astype(int) for r in REF.values()) if REF else 0           # how many references flag the file
    nov = float(((1 - np.asarray(k) / max(1, len(REF))) * (hit & (yv == 1))).sum() / yv.sum())
    log(f"VAL {name:40s} AUC {a:.4f}  TPR@1% {tpr:.3f}  novelty {nov:.3f}  S {(a + nov) / 2:.4f}")
    if not name.startswith("reference"):                  # one submission file per method
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        pd.DataFrame({"sample_id": va.sample_id, "membership_score": s[VAL]}).to_csv(f"{MD}/{slug}.csv", index=False)
    return (a + nov) / 2


def ln(s, rows):
    """per-language rank in [0,1] over the given rows"""
    o = np.zeros(len(s)); lg = files.lang.values[rows]
    for l in np.unique(lg):
        m = lg == l; o[m] = rankdata(s[m]) / m.sum()
    return o


for name, ref in REF.items():
    full = np.zeros(len(files)); full[VAL[L]] = ref; report(f"reference: {name}", full)

# ---- 1. SERSEM-style probes: every layer x 3 poolings, keep the 5 best by es AUC ----
dev = "cuda"


def probe(Xf, yf, Xe, ye, Xo, seed=0):
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6; T = lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev)
    tf, te, to = T(Xf), T(Xe), T(Xo); yt = torch.tensor(yf, dtype=torch.float32, device=dev); torch.manual_seed(seed)
    net = nn.Sequential(nn.Dropout(.2), nn.Linear(tf.shape[1], 256), nn.GELU(), nn.Dropout(.3), nn.Linear(256, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3); best, bad, state = -1, 0, None
    for ep in range(60):
        net.train()
        for j in torch.randperm(len(tf), device=dev).split(256):
            loss = nn.functional.binary_cross_entropy_with_logits(net(tf[j]).squeeze(1), yt[j]); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            auc = roc_auc_score(ye, net(te).squeeze(1).cpu().numpy())
        if auc > best:
            best, bad, state = auc, 0, {k: v.clone() for k, v in net.state_dict().items()}
        elif (bad := bad + 1) >= 6:
            break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        return best, net(to).squeeze(1).cpu().numpy()


OUT = np.r_[ST, VAL]                                     # rows each probe scores (blend fold + validation)
yfit, yes = y_all[FIT], y_all[ES]
cand = []
for pl, pname in enumerate(("mean", "entropy", "syntax")):
    for layer in range(nL):
        Xf, Xe, Xo = pool_rows(FIT, pl, layer), pool_rows(ES, pl, layer), pool_rows(OUT, pl, layer)
        auc, s = probe(Xf, yfit, Xe, yes, Xo); cand.append((auc, pname, layer, s))
    log(f"probes {pname}: best es AUC {max(c[0] for c in cand if c[1] == pname):.4f}")
cand.sort(key=lambda c: -c[0])
log("top-5 layers:", [(c[1], c[2], round(c[0], 4)) for c in cand[:5]])
def full(s_out):
    z = np.zeros(len(files)); z[OUT] = s_out; return z


P5 = full(np.mean([ln(c[3], OUT) for c in cand[:5]], 0)); report("SERSEM-style probe, top-5 layers", P5)
for pname in ("mean", "entropy", "syntax"):
    best = [c for c in cand if c[1] == pname][:5]
    report(f"probe top-5, {pname} pooling only", full(np.mean([ln(c[3], OUT) for c in best], 0)))

# ---- 2. scalar feature families, gradient boosting ----
# SCAL columns: 0-32 pass-1 scalars, 33..33+3nL attention, then ReCaLL/repeat (6), renaming (3)
A0 = 33; A1 = A0 + 3 * nL
FAM = {"loss family + syntax-weighted": list(range(0, 10)) + [26, 30, 31, 32],
       "loss-curve shape (CAMIA)": list(range(10, 26)) + [27, 28, 29],
       "attention": list(range(A0, A1)),
       "ReCaLL + repeat": list(range(A1, A1 + 6)),
       "renaming": list(range(A1 + 6, A1 + 9))}
X_all = np.c_[SCAL, GDS]; GCOL = list(range(SCAL.shape[1], X_all.shape[1]))


def gbm(cols, name):
    m = HistGradientBoostingClassifier(max_iter=500, learning_rate=.04, max_leaf_nodes=31, l2_regularization=1.0,
                                       early_stopping=True, validation_fraction=.15, random_state=SEED)
    m.fit(X_all[np.r_[FIT, ES]][:, cols], y_all[np.r_[FIT, ES]]); s = np.zeros(len(files))
    s[OUT] = ln(m.predict_proba(X_all[OUT][:, cols])[:, 1], OUT); report(f"GBM: {name}", s); return s


for nm, cols in FAM.items():
    gbm(cols, nm)
gbm(GCOL, "LoRA gradients (GDS)")
G_ALL = gbm(list(range(X_all.shape[1])), "all scalar families + GDS")

# ---- 3. LoRA classifier fine-tuned on the target (S5_LORA=1): never trained on the es / st / validation rows ----
LORA = None
if os.environ.get("S5_LORA"):
    if "train_lora_dp" not in globals():                  # notebook: inlined above; script: import
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from s2_lora import train_lora_dp
        from s2_extract import load_tok
    hold = set(files.sample_id.values[np.r_[ES, ST]])
    pool_tr = tr[~tr.sample_id.isin(hold)]
    ylt = (pool_tr.membership == "member").values.astype(np.float32)
    import gc; gc.collect(); torch.cuda.empty_cache()     # release what the probes cached on the GPU
    tok_l = load_tok(MODEL); hours = float(os.environ.get("S5_LORA_HOURS", 8))
    log(f"LoRA: {len(pool_tr)} training rows, selection = es rows ({len(ES)}), budget {hours} h")
    for attempt in range(3):
        sc_l, info_l = train_lora_dp(MODEL, tok_l, pool_tr.content.tolist(), ylt, files.content.values[ES].tolist(),
                                     y_all[ES].astype(np.float32), hours * 3600 - (time.time() - T0),
                                     devices=tuple(f"cuda:{k}" for k in range(max(1, torch.cuda.device_count()))),
                                     max_len=256, rank=128, lr=5e-5, depth=1.0, epochs=2, eval_every=1000, grad_ckpt=True,
                                     seed=100 * attempt, log=log, abort_below=0.66 if attempt < 2 else None)
        if not info_l.get("aborted"):
            break
        log(f"LoRA stuck at the start -> restart {attempt + 1}"); del sc_l, info_l; torch.cuda.empty_cache()
    log(f"LoRA best selection AUC {info_l['best_auc']:.4f} at step {info_l['best_step']} of {info_l['steps']}")
    LORA = np.zeros(len(files)); LORA[OUT] = ln(np.asarray(sc_l(files.content.values[OUT].tolist()), np.float64), OUT)
    report("LoRA classifier on the target (all layers, 256 tok)", LORA)

# ---- 4. blend: weights chosen on the st fold only ----
ys = y_all[ST]; nst = len(ST)


def st_score(s):
    a = roc_auc_score(ys, s); fp, tp, _ = roc_curve(ys, s); return (a + tp[fp <= .01].max()) / 2


COMP = [P5, G_ALL] + ([LORA] if LORA is not None else [])
grid = [w for w in np.array(np.meshgrid(*[np.linspace(0, 1, 11)] * len(COMP))).reshape(len(COMP), -1).T if abs(w.sum() - 1) < 1e-9]
best_w = max(grid, key=lambda w: st_score(sum(wi * c[ST] for wi, c in zip(w, COMP))))
log("blend weights (probes, scalars" + (", LoRA" if LORA is not None else "") + ") chosen on st fold:", np.round(best_w, 1))
FINAL = sum(wi * c for wi, c in zip(best_w, COMP)); report("FINAL blend", FINAL)

sub_out = pd.DataFrame({"sample_id": va.sample_id, "membership_score": FINAL[VAL]})
sub_out.to_csv("/kaggle/working/submission.csv", index=False); log("wrote /kaggle/working/submission.csv", sub_out.shape)
