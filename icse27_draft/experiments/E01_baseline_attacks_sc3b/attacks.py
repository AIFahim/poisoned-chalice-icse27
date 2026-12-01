"""Compute several MIA scores in ONE forward pass and compare on the labeled validation split.
Scores (higher = more likely member):
  neg_loss   : baseline (-mean token loss)
  mink20     : mean of the lowest-20% token log-probs (Min-K% Prob, Shi et al.)
  mink20pp   : Min-K%++ (per-position vocab-normalized z-scores, Zhang et al.)
  zlib       : neg_loss / len(zlib.compress(text))  (Carlini et al.)
"""
import argparse, sys, math, zlib, numpy as np, pandas as pd, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric import evaluate
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

LANGS = ["Go", "Java", "Python", "Ruby", "Rust"]
K = 0.20

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bigcode/starcoder2-3b")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--langs", nargs="+", default=LANGS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--out", default="scores_attacks.csv")
    ap.add_argument("--device-map", default=None, help="set to 'auto' to shard across GPUs")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    print(f"device={dev} dtype={dtype}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if args.device_map:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map=args.device_map).eval()
        in_dev = model.get_input_embeddings().weight.device
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(dev).eval()
        in_dev = dev
    print("input_device", in_dev, flush=True)

    @torch.inference_mode()
    def scores(text):
        enc = tok(text, return_tensors="pt", truncation=True, max_length=args.max_length).to(in_dev)
        ids = enc["input_ids"]
        if ids.shape[1] < 2:
            return {k: math.nan for k in ("neg_loss","mink20","mink20pp","zlib")}
        logits = model(**enc, use_cache=False).logits[0].float()   # (T, V)
        logp = torch.log_softmax(logits, dim=-1)                    # (T, V)
        tgt = ids[0, 1:]                                            # next tokens
        lp = logp[:-1]                                              # predict pos 1..T-1
        tok_lp = lp[torch.arange(lp.shape[0]), tgt]                # (T-1,) target log-probs
        neg_loss = tok_lp.mean().item()
        # Min-K%: mean of lowest-K% token log-probs
        n = tok_lp.shape[0]; k = max(1, int(n * K))
        mink = torch.topk(tok_lp, k, largest=False).values.mean().item()
        # Min-K%++: per-position vocab-normalized z of the target token
        mu = lp.mean(dim=-1); sigma = lp.std(dim=-1) + 1e-6
        z = (tok_lp - mu) / sigma
        minkpp = torch.topk(z, k, largest=False).values.mean().item()
        # zlib
        zl = len(zlib.compress(text.encode("utf-8", "ignore"))) or 1
        return {"neg_loss": neg_loss, "mink20": mink, "mink20pp": minkpp, "zlib": neg_loss / zl}

    rows = []
    for lang in args.langs:
        df = load_dataset("Poisoned-Chalice/ICSE-2027-public", lang)[args.split].to_pandas()
        if args.limit: df = df.head(args.limit)
        df["label"] = (df["membership"] == "member").astype(int)
        recs = []
        for i, t in enumerate(df["content"].tolist()):
            recs.append(scores(t))
            if (i+1) % 250 == 0: print(f"  {lang}: {i+1}/{len(df)}", flush=True)
        sc = pd.DataFrame(recs); sc["label"] = df["label"].values; sc["lang"] = lang
        rows.append(sc)
        print(f"[{lang}]", {a: round(evaluate(sc['label'], sc[a])['auc'],4) for a in ('neg_loss','mink20','mink20pp','zlib')}, flush=True)

    alldf = pd.concat(rows, ignore_index=True); alldf.to_csv(args.out, index=False)
    print("\n=== POOLED (all langs) ===", flush=True)
    for a in ("neg_loss","mink20","mink20pp","zlib"):
        print(f"  {a:9s}: {evaluate(alldf['label'], alldf[a])}", flush=True)

if __name__ == "__main__":
    main()
