"""Shape-agnostic activation extractor: works for ANY decoder-only causal LM.

Written to satisfy the Stage 2 rules ("load the model from the fixed path", "assume nothing
about its shape"): the layer depths are derived as fractions of num_hidden_layers, and the
feature width follows the model's hidden_size. Nothing about StarCoder2 is assumed.
"""
import argparse, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
ap=argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="HF id OR local path (Stage 2: the fixed path)")
ap.add_argument("--csv", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max-length", type=int, default=512)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=-1)
ap.add_argument("--load-4bit", action="store_true",
                help="4-bit NF4. Required for >20B: fp16 does not fit and transformers silently offloads to CPU (~50x slower).")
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
bad=[n for n,q in model.named_parameters() if q.device.type in ("meta","cpu")]
if bad:
    raise SystemExit(f"ABORT: {len(bad)} params on CPU/meta - model does not fit. Use --load-4bit "
                     "and/or --constraint=l40s|a100|h100.")
dev=model.get_input_embeddings().weight.device
nL=model.config.num_hidden_layers
LAYERS=[max(1,round(nL*f)) for f in (0.25,0.50,0.75,1.00)]   # depth fractions, not fixed indices
H=model.config.hidden_size
print(f"model={a.model} layers={nL} hidden={H} probe_layers={LAYERS} feat_dim={len(LAYERS)*H}",flush=True)
@torch.inference_mode()
def feats(text):
    enc=tok(str(text), return_tensors="pt", truncation=True, max_length=a.max_length).to(dev)
    if enc["input_ids"].shape[1] < 2:
        return np.zeros(len(LAYERS)*H, np.float32)
    hs=model(**enc).hidden_states
    return np.concatenate([hs[l][0].float().mean(0).cpu().numpy() for l in LAYERS])
df=pd.read_csv(a.csv)
if a.end>=0 or a.start>0:
    df=df.iloc[a.start:(None if a.end<0 else a.end)].reset_index(drop=True)
print("rows",len(df),flush=True)
X=[]
for i,t in enumerate(df["content"].tolist()):
    X.append(feats(t))
    if (i+1)%500==0: print(f"  {i+1}/{len(df)}",flush=True)
np.save(a.out, np.vstack(X).astype(np.float16))
meta=df[["sample_id"]].copy()
if "membership" in df.columns: meta["membership"]=df["membership"].values
meta.to_csv(a.out.replace(".npy","_meta.csv"),index=False)
print("wrote",a.out,flush=True)
