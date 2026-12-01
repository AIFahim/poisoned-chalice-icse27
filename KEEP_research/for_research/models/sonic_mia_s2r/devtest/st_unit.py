import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, "/home/people/25275311/mia/src")
from s2_lora import train_lora
from transformers import AutoTokenizer
tr = pd.read_csv("/home/people/25275311/mia/data/train.csv").sample(320, random_state=0)
va = pd.read_csv("/home/people/25275311/mia/data/validation.csv").dropna(subset=["membership"]).sample(200, random_state=0)
tok = AutoTokenizer.from_pretrained("bigcode/starcoder2-3b"); tok.pad_token = tok.eos_token
score, info = train_lora("bigcode/starcoder2-3b", tok, tr.content.tolist(), (tr.membership == "member").values,
                         va.content.tolist()[:100], (va.membership == "member").values[:100], 900, epochs=2, rank=16,
                         lr=5e-5, depth=0.5, eval_every=10, pseudo_texts=va.content.tolist()[100:], pseudo_frac=0.1, pseudo_from=1,
                         log=lambda *x: print(*x, flush=True))
print("UNIT_OK", info["steps"], info["best_auc"], score(va.content.tolist()[:4]))
