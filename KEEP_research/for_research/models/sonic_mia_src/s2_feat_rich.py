"""Extra target-only feature families (research-ranked), one forward+backward pass per batch.

  rich  : per relative depth (0.25/0.5/0.75/1.0): max-pool, std-pool, last-token state
  ffn   : per layer, fraction of FFN neurons active (act_fn output > 0)   [NA-PDD-style]
  hist  : decile histograms of token log-probs and of Min-K%++ token z-scores  [Min-K%++/DC-PDD as features]
  grad  : per layer, L2 norm and L1/L2 ratio of d(mean token loss)/d(hidden state), plus input-embedding
          gradient norm  [GDS-style gradient profile; members sit nearer a loss minimum]
Batched backward is exact per file: a file's activations depend only on that file, so the gradient of
the summed batch loss w.r.t. its hidden states equals the gradient of its own loss.
"""
import os, sys, time, argparse, numpy as np, pandas as pd, torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM

DEPTHS = (0.25, 0.5, 0.75, 1.0)


def run(texts, tok, model, max_len=1024, tok_budget=8192, log=print, tag="", keep_rich=True):
    nL = model.config.num_hidden_layers; H = model.config.hidden_size
    LAY = sorted({max(1, min(nL, round(nL * f))) for f in DEPTHS})
    dev = model.get_input_embeddings().weight.device
    # FFN activation hooks: find the activation module inside each decoder layer's MLP
    layers = next(m for _, m in model.named_modules() if isinstance(m, nn.ModuleList) and len(m) == nL)
    acts = {}
    hooks = []
    for li, layer in enumerate(layers):
        act = None
        for n, mod in layer.named_modules():
            if ("mlp" in n or "ffn" in n) and n.split(".")[-1] in ("act", "act_fn", "activation_fn", "act_func"):
                act = mod; break
        if act is not None:
            hooks.append(act.register_forward_hook(lambda m, i, o, li=li: acts.__setitem__(li, o.detach())))
    log(f"[{tag}] ffn hooks on {len(hooks)}/{nL} layers")
    enc = tok([str(t) for t in texts], truncation=True, max_length=max_len)["input_ids"]
    order = sorted(range(len(enc)), key=lambda i: -len(enc[i]))
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    R = np.zeros((len(enc), 3 * len(LAY) * H if keep_rich else 1), np.float16)   # keep_rich=False: skip the pools
    FF = np.zeros((len(enc), nL), np.float32); HI = np.zeros((len(enc), 20), np.float32)
    G = np.zeros((len(enc), 2 * nL + 1), np.float32)
    emb = model.get_input_embeddings(); t0 = time.time(); i0 = 0; done = 0
    qs = np.linspace(0.05, 0.95, 10)
    try:
        while i0 < len(order):
            T = max(2, len(enc[order[i0]])); bs = max(1, min(32, tok_budget // T)); idx = order[i0:i0 + bs]
            ids = torch.full((len(idx), T), pad, dtype=torch.long); am = torch.zeros_like(ids)
            for r, i in enumerate(idx):
                ids[r, :len(enc[i])] = torch.tensor(enc[i]); am[r, :len(enc[i])] = 1
            ids = ids.to(dev); am = am.to(dev)
            x = emb(ids).detach().requires_grad_(True)
            acts.clear()
            o = model(inputs_embeds=x, attention_mask=am, output_hidden_states=True, use_cache=False)
            hs = o.hidden_states
            for h in hs:
                h.retain_grad()
            lp = torch.log_softmax(o.logits[:, :-1].float(), -1)
            tgt = ids[:, 1:]; m = am[:, 1:].float()
            tl = lp.gather(2, tgt[..., None]).squeeze(-1)                   # (B,T-1)
            n_tok = m.sum(1).clamp_min(1)
            loss = (-(tl * m).sum(1) / n_tok).sum()                         # sum of per-file mean losses
            loss.backward()
            with torch.no_grad():
                p = lp.exp(); mu = (p * lp).sum(-1); var = (p * lp * lp).sum(-1) - mu * mu
                z = (tl - mu) / var.clamp_min(1e-6).sqrt()
                for r, i in enumerate(idx):
                    n = int(am[r].sum())
                    if n < 3:
                        continue
                    sl = slice(1, n)
                    if keep_rich:
                        R[i] = torch.cat([torch.cat([hs[l][r, sl].float().max(0).values, hs[l][r, sl].float().std(0),
                                                     hs[l][r, n - 1].float()]) for l in LAY]).cpu().numpy()
                    tlr = tl[r, :n - 1].cpu().numpy(); zr = z[r, :n - 1].cpu().numpy()
                    HI[i] = np.concatenate([np.quantile(tlr, qs), np.quantile(zr, qs)])
                    for li, a in acts.items():
                        FF[i, li] = float((a[r, :n] > 0).float().mean())
                    gn = []
                    for l in range(1, nL + 1):
                        g = hs[l].grad[r, :n].float()
                        l2 = g.norm(); gn += [l2.item(), (g.abs().sum() / (l2 * g.numel() ** 0.5 + 1e-12)).item()]
                    G[i] = gn + [x.grad[r, :n].float().norm().item()]
            del o, hs, lp, x
            i0 += len(idx); done += len(idx)
            if done // 2000 != (done - len(idx)) // 2000:
                el = time.time() - t0; log(f"  [{tag}] {done}/{len(enc)} {el/done*1000:.0f} ms/file")
    finally:                                   # an OOM must not leave hooks (and their activations) behind
        for h in hooks:
            h.remove()
        acts.clear()
    return R, FF, HI, G


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--csv", nargs="+")
    ap.add_argument("--out", required=True); ap.add_argument("--max-len", type=int, default=1024)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model); tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    for c in a.csv:
        split = os.path.basename(c).replace(".csv", ""); df = pd.read_csv(c)
        R, FF, HI, G = run(df.content.tolist(), tok, model, a.max_len, tag=split, log=lambda *x: print(*x, flush=True))
        for k, v in (("rich", R), ("ffn", FF), ("hist", HI), ("grad", G)):
            np.save(f"{a.out}_{split}_{k}.npy", v)
    print("RICH_DONE", flush=True)
