"""Score a Kaggle CSV (sample_id, content[, membership]) with StarCoder2-3b and write a
submission (sample_id, membership_score). Uses min-k%++ (best high-precision in CV)."""
import argparse, math, zlib, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
K=0.20
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model", default="bigcode/starcoder2-3b")
    ap.add_argument("--csv", default="/home/people/25275311/mia/data/validation.csv")
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--score-col", default="neg_loss", choices=["neg_loss","mink20","mink20pp"])
    ap.add_argument("--device-map", default=None)
    ap.add_argument("--out", default="/home/people/25275311/mia/submission.csv")
    ap.add_argument("--full-out", default="/home/people/25275311/mia/scores_submit_all.csv")
    a=ap.parse_args()
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt=torch.float16 if dev.type=="cuda" else torch.float32
    tok=AutoTokenizer.from_pretrained(a.model)
    if a.device_map:
        model=AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, device_map=a.device_map).eval()
        dev=model.get_input_embeddings().weight.device
    else:
        model=AutoModelForCausalLM.from_pretrained(a.model, dtype=dt).to(dev).eval()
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
    negs=[];mks=[];mpps=[]
    for i,t in enumerate(df["content"].tolist()):
        n,mk,mp=sc(t); negs.append(n);mks.append(mk);mpps.append(mp)
        if (i+1)%500==0: print(f"  {i+1}/{len(df)}", flush=True)
    df["neg_loss"]=negs; df["mink20"]=mks; df["mink20pp"]=mpps
    df.to_csv(a.full_out, index=False)
    sub=df[["sample_id"]].copy(); sub["membership_score"]=df[a.score_col].values
    sub.to_csv(a.out, index=False)
    print("wrote", a.out, "using", a.score_col, "| rows", len(sub), flush=True)
    print(sub.head(3).to_string(), flush=True)
if __name__=="__main__": main()
