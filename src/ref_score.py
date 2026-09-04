"""Reference-model scores for the calibrated (ratio) MIA. Runs a model that did NOT train on
The Stack; per-sample neg_loss. Combine offline: ratio = neg_loss_target - neg_loss_ref."""
import argparse, sys, math, pandas as pd, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
LANGS = ["Go","Java","Python","Ruby","Rust"]
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-1.4b")
    ap.add_argument("--split", default="validation"); ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--out", default="scores_ref.csv")
    a=ap.parse_args()
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt=torch.float16 if dev.type=="cuda" else torch.float32
    print(f"ref={a.model} device={dev}", flush=True)
    tok=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model, dtype=dt).to(dev).eval()
    @torch.inference_mode()
    def nl(text):
        enc=tok(text, return_tensors="pt", truncation=True, max_length=a.max_length).to(dev)
        if enc["input_ids"].shape[1]<2: return math.nan
        return -model(**enc, labels=enc["input_ids"], use_cache=False).loss.item()
    rows=[]
    for lang in LANGS:
        df=load_dataset("Poisoned-Chalice/ICSE-2027-public", lang)[a.split].to_pandas()
        df["label"]=(df["membership"]=="member").astype(int)
        v=[nl(t) for t in df["content"].tolist()]
        rows.append(pd.DataFrame({"lang":lang,"label":df["label"].values,"ref_neg_loss":v}))
        print(f"  done {lang}", flush=True)
    pd.concat(rows, ignore_index=True).to_csv(a.out, index=False); print("saved", a.out, flush=True)
if __name__=="__main__": main()
