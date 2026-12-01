"""Stage 2 entry: self-contained, shape-agnostic membership inference.

Stage 2 re-executes this unmodified against a target model that was never disclosed, so the design
rule is: assume nothing, derive everything at runtime.

  Rule 01 "load the model from the fixed path"  -> resolve_model_path() DISCOVERS the attached
      model (env vars, then any Kaggle input dir holding a config.json). No hardcoded identifier;
      the Stage 1 id is only a last-resort fallback so the notebook still runs during development.
  Rule 02 "assume nothing about its shape"      -> probe depths are FRACTIONS of num_hidden_layers,
      feature width follows hidden_size, tokenizer/pad handled defensively.
  Rule 03 "score every file in the manifest"    -> every validation row gets a finite score.

Why everything is trained at runtime instead of shipping our tuned probes: our probe weights are
dimension-locked to StarCoder2-15b (24,576 = 4 x 6,144) and would not even load against a model
with a different hidden size. Training in-notebook makes the pipeline work for ANY target and
needs no auxiliary datasets. Validated by the Mellum-4B transfer test: a foreign 4B model
(llama arch, different tokenizer/corpus) reached val AUC 0.8501 with this same recipe.

The blend is the recipe that won Stage 1: a data-rich probe (high AUC) rank-averaged with a small
probe trained only on the labeled validation rows (high novelty / better in the low-FPR regime).
"""
import os, glob, json, math, numpy as np, pandas as pd, torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import rankdata

MAXLEN=512                 # 512 beat 2048 in a controlled ablation (mean-pooling dilutes)
BLEND_W=0.65               # rank weight on the data-rich probe; LB-tuned, flat 0.60-0.68
DEPTHS=(0.25,0.50,0.75,1.00)

def gpu_sanity():
    """Pick a device+dtype that this machine can actually execute.

    Kaggle run 1 died mid-featurisation with "CUDA error: no kernel image is available for
    execution on the device" -- the allocated GPU's compute capability had no compiled kernels in
    that torch build. Detect it up front with a tiny matmul instead of crashing thousands of files
    in, and degrade fp16 -> fp32 -> CPU rather than failing outright.
    """
    print(f"[env] torch {torch.__version__} cuda_available={torch.cuda.is_available()}", flush=True)
    if not torch.cuda.is_available():
        print("[env] no CUDA -> CPU (will be slow)", flush=True); return "cpu", torch.float32
    try:
        name=torch.cuda.get_device_name(0); cap=torch.cuda.get_device_capability(0)
        print(f"[env] GPU={name} capability=sm_{cap[0]}{cap[1]}", flush=True)
    except Exception as e:
        print(f"[env] could not query GPU ({e}) -> CPU", flush=True); return "cpu", torch.float32
    for dt in (torch.float16, torch.float32):
        try:
            a=torch.randn(64,64,device="cuda",dtype=dt); (a@a).sum().item()
            torch.cuda.synchronize()
            print(f"[env] GPU kernels OK with {dt}", flush=True); return "cuda", dt
        except Exception as e:
            print(f"[env] {dt} unusable on this GPU: {type(e).__name__}: {str(e)[:120]}", flush=True)
    print("[env] GPU present but unusable -> CPU (will be slow)", flush=True)
    return "cpu", torch.float32

def resolve_model_path():
    for var in ("PC_MODEL_PATH","TARGET_MODEL_PATH","MODEL_PATH","TARGET_MODEL"):
        p=os.environ.get(var)
        if p and os.path.exists(p): print(f"[model] from ${var}: {p}",flush=True); return p
    pats=["/kaggle/input/*/config.json","/kaggle/input/*/*/config.json",
          "/kaggle/input/*/*/*/config.json","/kaggle/model/**/config.json"]
    for pat in pats:
        for cfg in sorted(glob.glob(pat)):
            d=os.path.dirname(cfg)
            try: j=json.load(open(cfg))
            except Exception: continue
            if "num_hidden_layers" in j or "n_layer" in j:   # looks like a HF model dir
                print(f"[model] discovered attached model: {d}",flush=True); return d
    print("[model] WARNING: no attached model found; falling back to the Stage 1 id",flush=True)
    return "bigcode/starcoder2-3b"

def load_target(path, device=None, dtype=None):
    if device is None: device,dtype=gpu_sanity()
    tok=AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None: tok.pad_token=tok.eos_token or tok.unk_token
    kw={"output_hidden_states":True}
    kw["device_map"]="auto" if device=="cuda" else None
    try:
        m=AutoModelForCausalLM.from_pretrained(path, dtype=dtype, **kw).eval()
        if device=="cpu": m=m.to("cpu")
    except Exception as e:                       # too big for this GPU -> 4-bit rather than CPU spill
        print("[model] load failed (%s); retrying in 4-bit"%type(e).__name__,flush=True)
        from transformers import BitsAndBytesConfig
        q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.float16)
        m=AutoModelForCausalLM.from_pretrained(path, quantization_config=q, **kw).eval()
    nL=m.config.num_hidden_layers; H=m.config.hidden_size
    layers=sorted({max(1,min(nL,round(nL*f))) for f in DEPTHS})
    print(f"[model] layers={nL} hidden={H} probe_layers={layers} feat_dim={len(layers)*H}",flush=True)
    return tok,m,layers,H

@torch.inference_mode()
def featurize(texts, tok, model, layers, H, tag="", batch_size=8):
    """Mean-pool hidden states at `layers`, batched.

    Batched because the per-file loop is far too slow to finish inside a notebook wall-clock
    budget: on Kaggle's CPU fallback it managed 2,000 of 49,040 rows in 12 hours. Batching is a
    large speedup on any device and is what makes this survivable when the hardware is not what
    we hoped for.

    Padding is handled explicitly: we mean-pool over REAL tokens only, using the attention mask,
    so a padded batch gives exactly the same vector as the one-at-a-time version. Getting that
    wrong would silently blend pad embeddings into every short file.
    """
    dev=model.get_input_embeddings().weight.device
    out=np.zeros((len(texts),len(layers)*H),np.float16)
    order=sorted(range(len(texts)), key=lambda i: len(str(texts[i])))   # group similar lengths
    for s0 in range(0,len(order),batch_size):
        idxs=order[s0:s0+batch_size]
        batch=[str(texts[i]) for i in idxs]
        enc=tok(batch, return_tensors="pt", truncation=True, max_length=MAXLEN,
                padding=True).to(dev)
        mask=enc["attention_mask"]
        if int(mask.sum())==0: continue
        hs=model(**enc).hidden_states
        m=mask.unsqueeze(-1).to(hs[0].dtype)                 # (B,T,1)
        denom=m.sum(1).clamp(min=1)                          # (B,1) real-token counts
        feats=torch.cat([ (hs[l]*m).sum(1)/denom for l in layers ], dim=-1).float().cpu().numpy()
        for k,i in enumerate(idxs):
            if int(mask[k].sum())<2: continue                # rule 03: keep zeros, still scored
            out[i]=feats[k]
        done=s0+len(idxs)
        if done % max(batch_size*50,1000) < batch_size: print(f"  [{tag}] {done}/{len(texts)}",flush=True)
    return out

def fit_probe(X,y,seed=0,hidden=1024,epochs=200,patience=15):
    dev=PROBE_DEV if "PROBE_DEV" in globals() else ("cuda" if torch.cuda.is_available() else "cpu")
    mu=X.mean(0); sd=X.std(0)+1e-6; Xn=(X-mu)/sd
    idx=np.random.RandomState(seed).permutation(len(Xn)); cut=max(1,int(0.9*len(Xn)))
    tri,vai=idx[:cut],np.sort(idx[cut:])
    Xt=torch.tensor(Xn[tri]).to(dev); yt=torch.tensor(y[tri]).to(dev)
    Xe=torch.tensor(Xn[vai]).to(dev); ye=y[vai]
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(Xn.shape[1],hidden),nn.ReLU(),nn.Dropout(0.4),nn.Linear(hidden,1)).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4); lf=nn.BCEWithLogitsLoss()
    best=-1;st=None;pat=0
    for ep in range(epochs):
        net.train()
        for bi in range(0,len(Xt),4096):
            opt.zero_grad(); lf(net(Xt[bi:bi+4096]).squeeze(1),yt[bi:bi+4096]).backward(); opt.step()
        net.eval()
        with torch.no_grad(): p=torch.sigmoid(net(Xe).squeeze(1)).cpu().numpy()
        try: a=roc_auc_score(ye,p)
        except ValueError: a=0.5                       # degenerate holdout (tiny probe splits)
        if a>best: best=a;st={k:v.clone() for k,v in net.state_dict().items()};pat=0
        else: pat+=1
        if pat>=patience: break
    net.load_state_dict(st); net.eval()
    def predict(Z):
        Zn=(Z-mu)/sd
        with torch.no_grad():
            return torch.sigmoid(net(torch.tensor(Zn).to(dev)).squeeze(1)).cpu().numpy()
    return predict,best
