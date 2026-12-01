"""FSD (Fine-tuned Score Deviation, ICLR'25) on the TARGET: briefly LoRA-fine-tune the target as a
causal LM on known NON-members, then score every file by how much its loss moves.

Non-members' loss drops a lot after this fine-tuning (they share the unseen distribution), members' loss
barely moves. Target-only: the reference is the target itself plus a small adapter; our labeled
non-members are calibration data (Rule 5.d allows external data to calibrate reference models).
Features per file (base = adapter off, ft = adapter on): nll, mink20, minkpp20 for both + deltas.
The fine-tuning files are recorded in <out>_fsd_used.npy and must be EXCLUDED from evaluation.
"""
import os, sys, time, math, argparse, numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s2_lora import LoRALinear, add_lora, lora_targets, _batches


def token_stats(model, tok, texts, max_len, dev, bs=8, dtype=torch.bfloat16):
    enc = tok([str(t) for t in texts], truncation=True, max_length=max_len)["input_ids"]
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    out = np.zeros((len(enc), 3), np.float32); idx = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    with torch.no_grad():
        for j, ids, am in _batches(enc, idx, bs, pad):
            ids = ids.to(dev); am = am.to(dev)
            with torch.autocast("cuda", dtype=dtype):
                lg = model(input_ids=ids, attention_mask=am, use_cache=False).logits
            for r, i in enumerate(j):
                n = int(am[r].sum())
                if n < 3:
                    continue
                lp = torch.log_softmax(lg[r, :n - 1].float(), -1); t = ids[r, 1:n]
                tl = lp.gather(1, t[:, None]).squeeze(1); p = lp.exp()
                mu = (p * lp).sum(-1); sd = ((p * lp * lp).sum(-1) - mu * mu).clamp_min(1e-6).sqrt()
                k = max(1, int(0.2 * tl.numel()))
                out[i] = [(-tl).mean().item(), (-torch.topk(tl, k, largest=False).values).mean().item(),
                          torch.topk((tl - mu) / sd, k, largest=False).values.mean().item()]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n-ft", type=int, default=2000); ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--which", default="nonmember")
    a = ap.parse_args()
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(a.model); tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    dev = model.get_input_embeddings().weight.device
    tr = pd.read_csv("data/train.csv"); va = pd.read_csv("data/validation.csv")
    want = "non-member" if a.which == "nonmember" else "member"
    pool = np.where(tr.membership.values == want)[0]
    used = np.random.RandomState(0).choice(pool, a.n_ft, replace=False); np.save(f"{a.out}_fsd_used.npy", used)
    tg = lora_targets(model); add_lora(model, tg, 16, 32)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    loras = [m for m in model.modules() if isinstance(m, LoRALinear)]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    enc = tok(tr.content.values[used].tolist(), truncation=True, max_length=a.max_len)["input_ids"]
    pad = tok.pad_token_id; model.train(); t0 = time.time(); rng = np.random.RandomState(1)
    for ep in range(a.epochs):
        for j, ids, am in _batches(enc, list(rng.permutation(len(enc))), 8, pad):
            ids = ids.to(dev); am = am.to(dev); lab = ids.masked_fill(am == 0, -100)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=am, labels=lab, use_cache=False).loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        print(f"[fsd] epoch {ep} loss {loss.item():.4f} {(time.time()-t0)/60:.1f} min", flush=True)
    model.eval()
    for split, df in (("train", tr), ("validation", va)):
        ft = token_stats(model, tok, df.content.tolist(), a.max_len, dev)
        for m in loras:
            m.scale_saved = m.scale; m.scale = 0.0           # adapter off -> base target
        base = token_stats(model, tok, df.content.tolist(), a.max_len, dev)
        for m in loras:
            m.scale = m.scale_saved
        np.save(f"{a.out}_{split}_fsd.npy", np.concatenate([base, ft, base - ft, (base - ft) / (np.abs(base) + 1e-3)], 1))
        print(f"[fsd] {split} done {(time.time()-t0)/60:.1f} min", flush=True)
    print("FSD_DONE", flush=True)
