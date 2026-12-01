"""Debug the runtime LoRA trainer: small train set, frequent eval, a few configurations."""
import sys, os, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s2_lora import train_lora
from transformers import AutoTokenizer
M = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
tr = pd.read_csv("data/train.csv").sample(N, random_state=0); va = pd.read_csv("data/validation.csv").dropna(subset=["membership"]).sample(600, random_state=0)
tok = AutoTokenizer.from_pretrained(M); tok.pad_token = tok.pad_token or tok.eos_token
for name, kw in [("head_only", dict(head_only=True, lr=1e-4)), ("lora_lr1e-4", dict(lr=1e-4)),
                 ("lora_lr3e-5", dict(lr=3e-5)), ("lora_mid", dict(lr=1e-4, pool="mid")), ("lora_last", dict(lr=1e-4, pool="last"))]:
    print("=====", name, flush=True)
    _, info = train_lora(M, tok, tr.content.tolist(), (tr.membership == "member").values, va.content.tolist(),
                         (va.membership == "member").values, 25 * 60, eval_every=50, **kw)
    print("=====", name, "best", info["best_auc"], info["hist"], flush=True)
    torch.cuda.empty_cache()
