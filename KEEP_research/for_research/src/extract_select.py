"""Selective-pooling extraction: compress a 2048-token window by SELECTING tokens, not averaging.

Motivation from our own ablation: at 2048 tokens a flat mean scored 0.8598 vs 0.8698 at 512 -- the
extra tokens carried signal (adding max-pool recovered +0.011) but the unweighted mean washed it
out. So the failure was the compression, not the coverage.

Selection criterion comes from the Min-K% family (Shi et al.; "What Hard Tokens Reveal",
arXiv 2601.20885): low-confidence tokens carry disproportionate membership signal, because a
memorised file is predicted well even where prediction is hard. Min-K% is our best pre-probe
attack (LB 0.363 vs 0.283 for plain loss) but has only ever been applied to LOSS. Here we apply
the same selection to ACTIVATIONS.

Emits one file per pooling so combinations can be ablated offline without re-running the model:
  mean   - all tokens (the known 0.8598 baseline)
  mink20 - mean over the 20% LOWEST-probability tokens   <- the hypothesis
  maxk20 - mean over the 20% HIGHEST-probability tokens   <- the converse
  surp   - surprisal-weighted mean (soft, no threshold)
  max    - elementwise max (recovered +0.011 in the earlier ablation)

Alignment note: logits at position i predict token i+1, so token t's surprisal pairs with hidden
state at position t. We drop position 0 (no prediction) and align hs[1:] with logprobs[:-1].
Getting this off by one would pair every token's activation with a neighbour's surprisal.
"""
import argparse, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
ap=argparse.ArgumentParser()
ap.add_argument("--model", default="bigcode/starcoder2-15b")
ap.add_argument("--adapter", default=None, help="optional LoRA adapter (fine-tuned backbone)")
ap.add_argument("--csv", required=True)
ap.add_argument("--out-prefix", required=True)
ap.add_argument("--chunk", type=int, default=512)
ap.add_argument("--max-chunks", type=int, default=4)
ap.add_argument("--k", type=float, default=0.20)
ap.add_argument("--load-4bit", action="store_true")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=-1)
a=ap.parse_args()
tok=AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None: tok.pad_token=tok.eos_token
kw=dict(device_map="auto", output_hidden_states=True)
if a.load_4bit:
    kw["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                                                 bnb_4bit_compute_dtype=torch.float16)
else: kw["dtype"]=torch.float16
model=AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()
if a.adapter:
    from peft import PeftModel
    model=PeftModel.from_pretrained(model, a.adapter).eval()
bad=[n for n,q in model.named_parameters() if q.device.type in ("meta","cpu")]
if bad: raise SystemExit(f"ABORT: {len(bad)} params on CPU/meta - use --load-4bit / bigger GPU")
dev=model.get_input_embeddings().weight.device
nL=model.config.num_hidden_layers; H=model.config.hidden_size
LAYERS=[max(1,round(nL*f)) for f in (0.25,0.50,0.75,1.00)]
POOLS=["mean","mink20","maxk20","surp","max"]
print(f"model={a.model} adapter={a.adapter} layers={nL} hidden={H} probe_layers={LAYERS} "
      f"coverage<={a.chunk*a.max_chunks} k={a.k} feat_dim_per_pool={len(LAYERS)*H}",flush=True)

@torch.inference_mode()
def feats(text):
    ids=tok(str(text), truncation=False)["input_ids"]
    if len(ids)<3: return {p:np.zeros(len(LAYERS)*H,np.float32) for p in POOLS}
    ids=ids[:a.chunk*a.max_chunks]
    hs_acc={l:[] for l in LAYERS}; lp_acc=[]
    for s in range(0,len(ids),a.chunk):
        w=ids[s:s+a.chunk]
        if len(w)<3: continue
        t=torch.tensor([w],device=dev)
        # output_hidden_states MUST be passed at call time: the config-level flag set in
        # from_pretrained is not propagated through PEFT's wrapper (returns hidden_states=None).
        out=model(input_ids=t, output_hidden_states=True)
        if out.hidden_states is None:
            raise SystemExit('ABORT: model returned no hidden_states - pass output_hidden_states=True at call time')
        logits=out.logits[0].float()                      # (T,V)
        logp=torch.log_softmax(logits,-1)[:-1]            # position i predicts token i+1
        tgt=t[0,1:]                                       # tokens 1..T-1
        tl=logp[torch.arange(logp.shape[0],device=dev),tgt]   # (T-1,) surprisal of each real token
        lp_acc.append(tl)
        for l in LAYERS:
            hs_acc[l].append(out.hidden_states[l][0,1:].float())   # align: hs of token 1..T-1
    if not lp_acc: return {p:np.zeros(len(LAYERS)*H,np.float32) for p in POOLS}
    lp=torch.cat(lp_acc,0)                                 # (N,)
    n=lp.shape[0]; k=max(1,int(n*a.k))
    lo=torch.topk(lp,k,largest=False).indices              # lowest-probability tokens
    hi=torch.topk(lp,k,largest=True).indices
    wsurp=torch.softmax(-lp,0).unsqueeze(1)                # surprisal weights, sum to 1
    out={p:[] for p in POOLS}
    for l in LAYERS:
        h=torch.cat(hs_acc[l],0)                           # (N,H) aligned with lp
        assert h.shape[0]==n, (h.shape,n)
        out["mean"].append(h.mean(0)); out["max"].append(h.max(0).values)
        out["mink20"].append(h[lo].mean(0)); out["maxk20"].append(h[hi].mean(0))
        out["surp"].append((h*wsurp).sum(0))
    return {p:torch.cat(v).cpu().numpy() for p,v in out.items()}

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
print("wrote",a.out_prefix,"_{%s}.npy"%",".join(POOLS),flush=True)
