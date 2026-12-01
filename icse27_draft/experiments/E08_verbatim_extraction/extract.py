"""Verbatim-extraction attack: prompt StarCoder2 with a file's prefix, greedily generate, and
measure how much of the true continuation it reproduces verbatim. High reproduction = memorized =
member. A signal orthogonal to loss -> targets the NOVELTY component (members loss attacks miss)."""
import argparse, math, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model", default="bigcode/starcoder2-15b")
    ap.add_argument("--csv", default="/home/people/25275311/mia/data/validation.csv")
    ap.add_argument("--prefix", type=int, default=192)   # prompt length (tokens)
    ap.add_argument("--gen", type=int, default=32)        # tokens to generate/compare
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--out", default="/home/people/25275311/mia/scores_extract_15b.csv")
    a=ap.parse_args()
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt=torch.float16 if dev.type=="cuda" else torch.float32
    tok=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, device_map=a.device_map).eval()
    in_dev=model.get_input_embeddings().weight.device
    P,G=a.prefix,a.gen
    @torch.inference_mode()
    def extract(text):
        ids=tok(str(text), truncation=True, max_length=P+G, return_tensors="pt")["input_ids"][0]
        if ids.shape[0] < P+2: return (math.nan, math.nan)   # too short
        pref=ids[:P].unsqueeze(0).to(in_dev); true=ids[P:P+G].to(in_dev)
        gen=model.generate(pref, max_new_tokens=int(true.shape[0]), do_sample=False,
                           pad_token_id=tok.eos_token_id or 0)
        cont=gen[0][P:P+true.shape[0]]
        n=min(cont.shape[0], true.shape[0])
        eq=(cont[:n]==true[:n])
        em=eq.float().mean().item()                         # exact-match rate
        # longest matching run from the start (verbatim prefix length)
        lcp=0
        for e in eq.tolist():
            if e: lcp+=1
            else: break
        return (em, lcp/max(n,1))
    df=pd.read_csv(a.csv)
    ems=[];lcps=[]
    for i,t in enumerate(df["content"].tolist()):
        e,l=extract(t); ems.append(e); lcps.append(l)
        if (i+1)%250==0: print(f"  {i+1}/{len(df)}", flush=True)
    out=df[["sample_id"]].copy()
    if "membership" in df.columns: out["membership"]=df["membership"].values
    out["extract_em"]=ems; out["extract_lcp"]=lcps
    out.to_csv(a.out, index=False)
    print("wrote", a.out, flush=True)
if __name__=="__main__": main()
