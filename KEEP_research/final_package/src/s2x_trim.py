"""Build the shippable helper package: each helper model cut to the decoder layers its adapter uses.

The adapters were trained with depth=0.5 (s2_lora.load_for_training keeps the first round(n*depth) layers),
so the top half of every helper is never run. This saves the kept layers (plus embeddings/final norm/lm_head)
as a normal HF checkpoint with num_hidden_layers=k, and copies the adapter with depth=1.0 so it loads as-is.
Layout:  <pkg>/models/<name>/  (safetensors + tokenizer)   <pkg>/adapters/<name>.pt
"""
import os, sys, json, argparse, shutil, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s2_lora import decoder_layers
from s2_extract import load_causal, load_tok
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("--pkg", required=True)
ap.add_argument("--helper", action="append", required=True, help="name=adapter.pt (repeatable)")
a = ap.parse_args()
os.makedirs(f"{a.pkg}/models", exist_ok=True); os.makedirs(f"{a.pkg}/adapters", exist_ok=True)

for h in a.helper:
    name, ad = h.split("=", 1)
    ck = torch.load(ad, map_location="cpu", weights_only=False)
    depth = ck["config"]["depth"]; src = ck["model_path"]
    m = load_causal(src, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    n = m.config.num_hidden_layers; k = max(1, round(n * depth))
    lname, layers = decoder_layers(m)
    parent = m.get_submodule(lname.rsplit(".", 1)[0]) if "." in lname else m
    setattr(parent, lname.rsplit(".", 1)[-1], nn.ModuleList(list(layers)[:k]))
    m.config.num_hidden_layers = k
    for attr in ("layer_types",):                      # per-layer config lists must match the new depth
        if isinstance(getattr(m.config, attr, None), list):
            setattr(m.config, attr, getattr(m.config, attr)[:k])
    out = f"{a.pkg}/models/{name}"
    m.save_pretrained(out, safe_serialization=True, max_shard_size="5GB"); load_tok(src).save_pretrained(out)
    cfg = dict(ck["config"], depth=1.0)
    torch.save({"lora_head_state": ck["lora_head_state"], "config": cfg, "model_path": f"models/{name}",
                "info": dict(ck.get("info", {}), source_model=src, kept_layers=k, of_layers=n)}, f"{a.pkg}/adapters/{name}.pt")
    size = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)) / 2**30
    print(f"{name}: {src} kept {k}/{n} layers -> {size:.1f} GiB", flush=True)
    del m
