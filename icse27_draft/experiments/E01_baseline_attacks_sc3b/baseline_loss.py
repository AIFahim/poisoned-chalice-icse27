"""Reproduce the negative-loss MIA baseline on StarCoder2-3b over the public ICSE-2027 data.
Prints AUC / TPR@1%FPR / TPR@0.1%FPR per language and pooled, so we can identify the metric."""
import argparse, sys, math, numpy as np, pandas as pd, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric import evaluate
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

LANGS = ["Go", "Java", "Python", "Ruby", "Rust"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bigcode/starcoder2-3b")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--langs", nargs="+", default=LANGS)
    ap.add_argument("--limit", type=int, default=None, help="samples per language (None=all)")
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--out", default="scores_loss.csv")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    print(f"device={dev} dtype={dtype} model={args.model}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(dev).eval()

    @torch.inference_mode()
    def neg_loss(text):
        enc = tok(text, return_tensors="pt", truncation=True, max_length=args.max_length).to(dev)
        if enc["input_ids"].shape[1] < 2:
            return math.nan
        return -model(**enc, labels=enc["input_ids"], use_cache=False).loss.item()

    rows = []
    for lang in args.langs:
        ds = load_dataset("Poisoned-Chalice/ICSE-2027-public", lang)[args.split]
        df = ds.to_pandas()
        if args.limit:
            df = df.head(args.limit)
        df["label"] = (df["membership"] == "member").astype(int)
        scores = []
        for i, text in enumerate(df["content"].tolist()):
            scores.append(neg_loss(text))
            if (i + 1) % 200 == 0:
                print(f"  {lang}: {i+1}/{len(df)}", flush=True)
        df["score"] = scores
        df["lang"] = lang
        res = evaluate(df["label"].values, df["score"].values)
        print(f"[{lang}] {res}", flush=True)
        rows.append(df[["lang", "content", "membership", "label", "score"]])

    alldf = pd.concat(rows, ignore_index=True)
    alldf.to_csv(args.out, index=False)
    pooled = evaluate(alldf["label"].values, alldf["score"].values)
    print(f"\n=== POOLED (all langs) === {pooled}", flush=True)

if __name__ == "__main__":
    main()
