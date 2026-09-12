"""Extract mean-pooled hidden states from the FINE-TUNED (LoRA) StarCoder2-15b backbone."""
import argparse, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, BitsAndBytesConfig
from peft import PeftModel
ap=argparse.ArgumentParser()
ap.add_argument("--base", default="bigcode/starcoder2-15b")
ap.add_argument("--adapter", required=True)
ap.add_argument("--csv", required=True)
ap.add_argument("--max-length", type=int, default=512)
ap.add_argument("--out", required=True)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=-1)
a=ap.parse_args()
tok=AutoTokenizer.from_pretrained(a.base); tok.pad_token=tok.pad_token or tok.eos_token
bnb=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
base=AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=2, quantization_config=bnb, device_map="auto", output_hidden_states=True)
base.config.pad_token_id=tok.pad_token_id
model=PeftModel.from_pretrained(base, a.adapter).eval()
in_dev=model.get_input_embeddings().weight.device
nL=base.config.num_hidden_layers; LAYERS=[nL//4,nL//2,3*nL//4,nL]
print("layers",LAYERS,"of",nL,flush=True)
@torch.inference_mode()
def feats(text):
    enc=tok(str(text), return_tensors="pt", truncation=True, max_length=a.max_length).to(in_dev)
    hs=model(**enc, output_hidden_states=True).hidden_states
    return np.concatenate([hs[l][0].float().mean(0).cpu().numpy() for l in LAYERS])
# parquet when available: CSV round-trips of source code break the parser at scale
# ("Buffer overflow caught - possible malformed input file") because files contain embedded
# newlines/quotes. Parquet stores arbitrary strings natively.
df=pd.read_parquet(a.csv) if str(a.csv).endswith(".parquet") else pd.read_csv(a.csv)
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
