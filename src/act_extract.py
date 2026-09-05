"""Extract mean-pooled intermediate activations from StarCoder2 for a SERSEM-style activation probe."""
import argparse, numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model", default="bigcode/starcoder2-15b")
    ap.add_argument("--csv", default="/home/people/25275311/mia/data/validation.csv")
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--out", required=True)
    a=ap.parse_args()
    dt=torch.float16
    tok=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, device_map="auto", output_hidden_states=True).eval()
    in_dev=model.get_input_embeddings().weight.device
    nL=model.config.num_hidden_layers
    LAYERS=sorted(set([nL//4, nL//2, 3*nL//4, nL]))   # a few depths (hidden_states idx 1..nL)
    print("layers:",LAYERS,"of",nL,flush=True)
    @torch.inference_mode()
    def feats(text):
        enc=tok(str(text), return_tensors="pt", truncation=True, max_length=a.max_length).to(in_dev)
        hs=model(**enc).hidden_states     # tuple len nL+1
        vecs=[hs[l][0].float().mean(0).cpu().numpy() for l in LAYERS]   # mean-pool over tokens
        return np.concatenate(vecs)
    df=pd.read_csv(a.csv); X=[]
    for i,t in enumerate(df["content"].tolist()):
        X.append(feats(t))
        if (i+1)%500==0: print(f"  {i+1}/{len(df)}",flush=True)
    X=np.vstack(X).astype(np.float16)
    np.save(a.out, X)
    meta=df[["sample_id"]].copy()
    if "membership" in df.columns: meta["membership"]=df["membership"].values
    meta.to_csv(a.out.replace(".npy","_meta.csv"), index=False)
    print("wrote",a.out,"shape",X.shape,flush=True)
if __name__=="__main__": main()
