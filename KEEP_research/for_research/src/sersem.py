"""SERSEM-style selective ENTROPY-WEIGHTED scoring: weight each token by the entropy of the model's
distribution there, emphasising informative tokens (comments/identifiers/strings) and down-weighting
predictable boilerplate. Membership shows up as unusually-low loss on high-entropy tokens."""
import argparse, math, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model", default="bigcode/starcoder2-15b")
    ap.add_argument("--csv", default="/home/people/25275311/mia/data/validation.csv")
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--out", required=True)
    a=ap.parse_args()
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt=torch.float16 if dev.type=="cuda" else torch.float32
    tok=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, device_map=a.device_map).eval()
    in_dev=model.get_input_embeddings().weight.device
    @torch.inference_mode()
    def score(text):
        enc=tok(str(text), return_tensors="pt", truncation=True, max_length=a.max_length).to(in_dev)
        ids=enc["input_ids"]
        if ids.shape[1]<2: return {k:math.nan for k in ("neg_loss","ew","ew2","hi_ent_mink")}
        logits=model(**enc, use_cache=False).logits[0].float()
        logp=torch.log_softmax(logits,dim=-1)
        p=logp.exp()
        H=-(p*logp).sum(-1)                       # per-position entropy (T,)
        tgt=ids[0,1:]; lp=logp[:-1]; Ht=H[:-1]     # predict pos 1..T-1
        tl=lp[torch.arange(lp.shape[0]),tgt]       # target log-probs
        neg=tl.mean().item()
        w=Ht.clamp_min(1e-6)
        ew=(w*tl).sum().item()/w.sum().item()      # entropy-weighted mean log-prob
        w2=w*w
        ew2=(w2*tl).sum().item()/w2.sum().item()
        # mean log-prob of the top-k highest-entropy (most informative) tokens
        k=max(1,int(0.3*tl.shape[0]))
        idx=torch.topk(Ht,k,largest=True).indices
        hi=tl[idx].mean().item()
        return {"neg_loss":neg,"ew":ew,"ew2":ew2,"hi_ent_mink":hi}
    df=pd.read_csv(a.csv); recs=[]
    for i,t in enumerate(df["content"].tolist()):
        recs.append(score(t))
        if (i+1)%500==0: print(f"  {i+1}/{len(df)}",flush=True)
    out=pd.DataFrame(recs); out["sample_id"]=df["sample_id"].values
    if "membership" in df.columns: out["membership"]=df["membership"].values
    out.to_csv(a.out,index=False); print("wrote",a.out,flush=True)
if __name__=="__main__": main()
