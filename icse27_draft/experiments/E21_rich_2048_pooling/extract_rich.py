"""Rich, shape-agnostic feature extraction.

Fixes the biggest known information loss: we truncated at 512 tokens, but the median file is 607
tokens and 55% exceed 512 -- we were seeing only ~21% of all tokens. This pools over up to
--max-chunks windows (default 4 x 512 = 2048 tok, ~80% coverage).

Also emits four poolings per layer instead of mean alone, each SAVED SEPARATELY so combinations
can be ablated offline without re-running the (expensive) forward passes:
  mean  - what we used before
  max   - peaks; memorisation may show up in extremes rather than averages
  std   - dispersion across tokens
  last  - final-token state (summary-like)

Shape-agnostic (Stage 2 rules 01/02): layer depths are fractions of num_hidden_layers and the
width follows hidden_size. Nothing about StarCoder2 is assumed.
"""
import argparse, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
ap=argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--csv", required=True)
ap.add_argument("--out-prefix", required=True)
ap.add_argument("--chunk", type=int, default=512)
ap.add_argument("--max-chunks", type=int, default=4)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=-1)
ap.add_argument("--load-4bit", action="store_true",
                help="4-bit NF4. Needed for 15b: fp16 (~32GB) does not fit and silently offloads to CPU, which is ~50x slower.")
a=ap.parse_args()
tok=AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None: tok.pad_token=tok.eos_token
kw=dict(device_map="auto", output_hidden_states=True)
if a.load_4bit:
    kw["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                 bnb_4bit_compute_dtype=torch.float16)
else:
    kw["dtype"]=torch.float16
model=AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()
if any(p.device.type=="meta" or p.device.type=="cpu" for p in model.parameters()):
    print("WARNING: part of the model is on CPU/meta -- will be very slow. Use --load-4bit.",flush=True)
# Fail loudly on CPU offload: a V100 cannot hold 15b fp16 and transformers silently offloads,
# which is ~50x slower. Constrain the job to a big GPU (--constraint=l40s|a100|h100) instead.
bad=[n for n,q in model.named_parameters() if q.device.type in ("meta","cpu")]
if bad:
    raise SystemExit(f"ABORT: {len(bad)} params on CPU/meta (e.g. {bad[0]}). "
                     "Model does not fit this GPU - resubmit with --constraint=l40s.")
dev=model.get_input_embeddings().weight.device
nL=model.config.num_hidden_layers; H=model.config.hidden_size
LAYERS=[max(1,round(nL*f)) for f in (0.25,0.50,0.75,1.00)]
POOLS=["mean","max","std","last"]
print(f"model={a.model} layers={nL} hidden={H} probe_layers={LAYERS} "
      f"coverage<={a.chunk*a.max_chunks}tok feat_dim_per_pool={len(LAYERS)*H}",flush=True)

@torch.inference_mode()
def feats(text):
    ids=tok(str(text), truncation=False)["input_ids"]
    if len(ids)<2: return {p:np.zeros(len(LAYERS)*H,np.float32) for p in POOLS}
    ids=ids[:a.chunk*a.max_chunks]
    per_layer={l:[] for l in LAYERS}          # collect token states across chunks
    for s in range(0,len(ids),a.chunk):
        w=ids[s:s+a.chunk]
        if len(w)<2: continue
        t=torch.tensor([w],device=dev)
        hs=model(input_ids=t).hidden_states
        for l in LAYERS: per_layer[l].append(hs[l][0].float())
    out={p:[] for p in POOLS}
    for l in LAYERS:
        h=torch.cat(per_layer[l],0)           # all tokens seen, across chunks
        out["mean"].append(h.mean(0).cpu().numpy())
        out["max"].append(h.max(0).values.cpu().numpy())
        out["std"].append(h.std(0).cpu().numpy() if h.shape[0]>1 else np.zeros(h.shape[1],np.float32))
        out["last"].append(h[-1].cpu().numpy())
    return {p:np.concatenate(v) for p,v in out.items()}

df=pd.read_csv(a.csv)
if a.end>=0 or a.start>0:
    df=df.iloc[a.start:(None if a.end<0 else a.end)].reset_index(drop=True)
print("rows",len(df),flush=True)
acc={p:[] for p in POOLS}
for i,t in enumerate(df["content"].tolist()):
    f=feats(t)
    for p in POOLS: acc[p].append(f[p])
    if (i+1)%250==0: print(f"  {i+1}/{len(df)}",flush=True)
for p in POOLS:
    np.save(f"{a.out_prefix}_{p}.npy", np.vstack(acc[p]).astype(np.float16))
meta=df[["sample_id"]].copy()
if "membership" in df.columns: meta["membership"]=df["membership"].values
meta.to_csv(f"{a.out_prefix}_meta.csv",index=False)
print("wrote",a.out_prefix,"_{mean,max,std,last}.npy",flush=True)
