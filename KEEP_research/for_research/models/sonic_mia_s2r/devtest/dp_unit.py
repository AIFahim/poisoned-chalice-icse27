import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, "/home/people/25275311/mia/src")
from s2_lora import train_lora_dp
from transformers import AutoTokenizer
tr = pd.read_csv("/home/people/25275311/mia/data/train.csv").sample(640, random_state=0)
va = pd.read_csv("/home/people/25275311/mia/data/validation.csv").dropna(subset=["membership"]).sample(200, random_state=0)
tok = AutoTokenizer.from_pretrained("bigcode/starcoder2-3b"); tok.pad_token = tok.eos_token
score, info = train_lora_dp("bigcode/starcoder2-3b", tok, tr.content.tolist(), (tr.membership == "member").values,
                            va.content.tolist(), (va.membership == "member").values, 600, devices=("cuda:0", "cuda:0"),
                            rank=128, lr=5e-5, epochs=2, eval_every=10, dtype=torch.bfloat16, grad_ckpt="auto",
                            log=lambda *x: print(*x, flush=True))
print("DPUNIT_OK", info["steps"], info["best_auc"], score(va.content.tolist()[:3]))
