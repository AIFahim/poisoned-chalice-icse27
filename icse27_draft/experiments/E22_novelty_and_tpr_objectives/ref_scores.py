"""Reference-attack scores (neg_loss, Min-K%20, Min-K%++) over a row range of a CSV.

Needed to build the novelty weights w_i = 1 - k_i/N for train.csv: k_i counts how many reference
attacks catch member i at 1% FPR. Scored with the TARGET model (starcoder2-3b) so k_i approximates
what the organisers' reference attacks catch. Writes only ids+scores (not `content`) to stay small.
"""
import argparse, math, numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
K=0.20
ap=argparse.ArgumentParser()
ap.add_argument("--model", default="bigcode/starcoder2-3b")
ap.add_argument("--csv", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max-length", type=int, default=512)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=-1)
a=ap.parse_args()
tok=AutoTokenizer.from_pretrained(a.model)
model=AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, device_map="auto").eval()
dev=model.get_input_embeddings().weight.device
print("model",a.model,"layers",model.config.num_hidden_layers,flush=True)
@torch.inference_mode()
def sc(text):
    enc=tok(str(text), return_tensors="pt", truncation=True, max_length=a.max_length).to(dev)
    ids=enc["input_ids"]
    if ids.shape[1]<2: return (math.nan,)*3
    logits=model(**enc, use_cache=False).logits[0].float()
    logp=torch.log_softmax(logits,dim=-1); tgt=ids[0,1:]; lp=logp[:-1]
    tl=lp[torch.arange(lp.shape[0]),tgt]; n=tl.shape[0]; k=max(1,int(n*K))
    neg=tl.mean().item()
    mink=torch.topk(tl,k,largest=False).values.mean().item()
    mu=lp.mean(-1); sd=lp.std(-1)+1e-6; z=(tl-mu)/sd
    mpp=torch.topk(z,k,largest=False).values.mean().item()
    return neg,mink,mpp
df=pd.read_csv(a.csv)
if a.end>=0 or a.start>0:
    df=df.iloc[a.start:(None if a.end<0 else a.end)].reset_index(drop=True)
print("rows",len(df),flush=True)
rows=[]
for i,t in enumerate(df["content"].tolist()):
    rows.append(sc(t))
    if (i+1)%1000==0: print(f"  {i+1}/{len(df)}",flush=True)
out=df[["sample_id"]].copy()
if "membership" in df.columns: out["membership"]=df["membership"].values
out[["neg_loss","mink20","mink20pp"]]=np.array(rows,dtype=np.float32)
out.to_csv(a.out,index=False)
print("wrote",a.out,flush=True)
