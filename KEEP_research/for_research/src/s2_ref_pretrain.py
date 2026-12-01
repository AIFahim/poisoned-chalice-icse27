"""Pre-train a reference-model LoRA classifier OFFLINE on the Stage 1 labels, to ship with the Stage 2 entry.

The reference model is fixed and public (e.g. CodeLlama-34B), so its adapter does not depend on the hidden
target: training it once here, with a generous budget, frees the Stage 2 run's 24 h for the target.
Training rows = train.csv minus the hash-selected rows (same `sel_mask` as the entry, which uses them to
choose blend weights) - and no validation rows, so the Stage 1 public LB stays an honest unseen-data score.
Output: {"lora_head_state", "config", "model_path", "info"} -> pass via PC_REF_ADAPTERS.
"""
import os, sys, json, argparse, hashlib, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s2_lora import train_lora
from s2_extract import load_tok

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--rank", type=int, default=64); ap.add_argument("--max-len", type=int, default=512)
ap.add_argument("--depth", type=float, default=0.5); ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--budget-h", type=float, default=20)
ap.add_argument("--train", default="data/train.csv")
a = ap.parse_args()

tr = pd.read_csv(a.train).dropna(subset=["membership"])
sel = np.array([int(hashlib.md5(str(x).encode()).hexdigest(), 16) % 33 == 0 for x in tr.sample_id])
y = (tr.membership == "member").values.astype(np.float32)
print(f"train rows {int((~sel).sum())}, selection rows {int(sel.sum())}", flush=True)
tok = load_tok(a.model)
cfg = dict(epochs=a.epochs, max_len=a.max_len, depth=a.depth, rank=a.rank, lr=a.lr, hardneg=0.0,
           train_chunk="first", score_chunks=1)
score, info = train_lora(a.model, tok, tr.content.values[~sel].tolist(), y[~sel], tr.content.values[sel].tolist(), y[sel],
                         a.budget_h * 3600, dtype=torch.bfloat16, device="cuda:0", eval_every=500,
                         log=lambda *x: print(*x, flush=True), **cfg)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
meta = {k: v for k, v in info.items() if k not in ("embed", "state")}
torch.save({"lora_head_state": info["state"], "config": cfg, "model_path": a.model, "info": meta}, a.out)
print("REF_PRETRAIN_DONE", json.dumps(meta, default=str), "->", a.out,
      f"{os.path.getsize(a.out)/2**20:.0f} MiB", flush=True)
