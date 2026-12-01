"""Richer activation extraction: 8 layer depths, mean-pool AND last-token pooling."""
import argparse, numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model", default="bigcode/starcoder2-15b")
    ap.add_argument("--csv", default="/home/people/25275311/mia/data/validation.csv")
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--out", required=True)
    a=ap.parse_args()
    tok=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, device_map="auto", output_hidden_states=True).eval()
    in_dev=model.get_input_embeddings().weight.device
    nL=model.config.num_hidden_layers
    LAYERS=[int(round(f*nL)) for f in (0.15,0.3,0.4,0.5,0.6,0.7,0.85,1.0)]
    LAYERS=sorted(set(max(1,l) for l in LAYERS))
    print("layers:",LAYERS,"of",nL,flush=True)
    @torch.inference_mode()
    def feats(text):
        enc=tok(str(text), return_tensors="pt", truncation=True, max_length=a.max_length).to(in_dev)
        hs=model(**enc).hidden_states
        v=[]
        for l in LAYERS:
            h=hs[l][0].float()
            v.append(h.mean(0).cpu().numpy())     # mean-pool
            v.append(h[-1].cpu().numpy())          # last-token
        return np.concatenate(v)
    df=pd.read_csv(a.csv); X=[]
    for i,t in enumerate(df["content"].tolist()):
        X.append(feats(t))
        if (i+1)%500==0: print(f"  {i+1}/{len(df)}",flush=True)
    X=np.vstack(X).astype(np.float16); np.save(a.out,X)
    meta=df[["sample_id"]].copy()
    if "membership" in df.columns: meta["membership"]=df["membership"].values
    meta.to_csv(a.out.replace(".npy","_meta.csv"),index=False)
    print("wrote",a.out,"shape",X.shape,flush=True)
if __name__=="__main__": main()
