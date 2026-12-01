"""Stage 2 featuriser: one batched forward pass of the TARGET model per file -> everything we need.

This is the code path the Stage 2 notebook runs, and also what the leave-one-model-out rehearsal
runs against stand-in "hidden" models, so the rehearsal measures the real thing.

Rule 5.d: every feature here comes from the target model (hidden states + its own token
probabilities). Rule 02: depths are fractions of num_hidden_layers, widths follow hidden_size,
vocab/context come from the tokenizer/config.

Per file, from a single pass over the first MAX_LEN tokens:
  hidden-state pools at 4 relative depths (each 4*H wide)
    head  - mean over the first HEAD tokens (512 won the Stage 1 context ablation for mean-pooling)
    mean  - mean over all MAX_LEN tokens
    mink  - mean over the 20% LOWEST-probability tokens (selective pooling, +TPR@1% in Stage 1)
  scalars (the classic loss-family attacks, which double as novelty reference proxies)
A causal model's states for the first HEAD tokens do not depend on later tokens, so `head` is
exact, not an approximation, even though the pass runs to MAX_LEN.

Alignment: logits at position i predict token i+1, so token t's surprisal pairs with the hidden
state at position t; position 0 has no prediction and is dropped.
"""
import os, time, zlib, math, numpy as np, torch

DEPTHS = (0.25, 0.50, 0.75, 1.00)
POOLS = ("head", "mean", "mink")
SCALARS = ("nll", "nll_head", "mink20", "minkpp20", "zlib", "ent", "top1", "nll_std", "ntok")


def load_tok(path):
    """Tokenizer from the fixed path; retries with trust_remote_code for custom-code checkpoints."""
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(path)
    except Exception as e:
        print(f"[load] tokenizer standard load failed ({type(e).__name__}); trying trust_remote_code / slow", flush=True)
        tok = None
        for kw in ({"trust_remote_code": True}, {"use_fast": False}, {"use_fast": False, "trust_remote_code": True}):
            try:
                tok = AutoTokenizer.from_pretrained(path, **kw); break
            except Exception as e2:
                print(f"[load] tokenizer {kw} failed ({type(e2).__name__})", flush=True)
        if tok is None:
            raise
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token or tok.convert_ids_to_tokens(0)
    tok.padding_side = "right"
    return tok


def load_causal(path, **kw):
    """CausalLM from the fixed path; retries with trust_remote_code (e.g. SantaCoder-style repos)."""
    from transformers import AutoModelForCausalLM
    import transformers
    # the starter container pins transformers>=4.48,<6: `dtype=` only exists from 4.56; older needs `torch_dtype=`
    _v = tuple(int(x) for x in transformers.__version__.split(".")[:2] if x.isdigit())
    if "dtype" in kw and _v < (4, 56):
        kw["torch_dtype"] = kw.pop("dtype")
    # 4.x needs accelerate for low_cpu_mem_usage (absent from the starter container); 5.x ignores the flag
    import importlib.util
    if kw.get("low_cpu_mem_usage") and _v < (5, 0) and importlib.util.find_spec("accelerate") is None:
        kw.pop("low_cpu_mem_usage")
    try:
        return AutoModelForCausalLM.from_pretrained(path, **kw)
    except (ValueError, KeyError, OSError, ImportError, AttributeError) as e:
        print(f"[load] standard load failed ({type(e).__name__}: {str(e)[:120]}); retrying with trust_remote_code", flush=True)
        return AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, **kw)


def layer_ids(nL):
    return sorted({max(1, min(nL, round(nL * f))) for f in DEPTHS})


@torch.inference_mode()
def featurize(texts, tok, model, max_len=1024, head=512, k=0.20, tok_budget=16384, log=None, tag=""):
    log = log or (lambda *x: print(*x, flush=True))
    nL = model.config.num_hidden_layers; H = model.config.hidden_size
    LAY = layer_ids(nL); D = len(LAY) * H
    dev = model.get_input_embeddings().weight.device
    N = len(texts)
    out = {p: np.zeros((N, D), np.float16) for p in POOLS}
    sc = np.zeros((N, len(SCALARS)), np.float32)
    enc_all = tok([str(t) for t in texts], add_special_tokens=True, truncation=True,
                  max_length=max_len)["input_ids"]
    order = sorted(range(N), key=lambda i: -len(enc_all[i]))      # longest first: OOM shows early
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    t0 = time.time(); done = 0; i0 = 0; bs_cap = 64; ooms = 0
    while i0 < N:
        T = max(2, len(enc_all[order[i0]]))
        bs = max(1, min(bs_cap, tok_budget // T))
        idx = order[i0:i0 + bs]
        try:
            ids = torch.full((len(idx), T), pad, dtype=torch.long)
            am = torch.zeros((len(idx), T), dtype=torch.long)
            for r, i in enumerate(idx):
                e = enc_all[i][:T]; ids[r, :len(e)] = torch.tensor(e); am[r, :len(e)] = 1
            ids = ids.to(dev); am = am.to(dev)
            o = model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False)
            hs = [o.hidden_states[l] for l in LAY]
            for r, i in enumerate(idx):
                n = int(am[r].sum())
                if n < 3:
                    continue                                    # keeps zeros; still scored (rule 03)
                lg = o.logits[r, :n - 1].float()
                lp = torch.log_softmax(lg, -1)
                tgt = ids[r, 1:n]
                tl = lp.gather(1, tgt[:, None]).squeeze(1)        # log p(token t), t=1..n-1
                p = lp.exp()
                mu = (p * lp).sum(-1); ent = -mu
                var = (p * lp * lp).sum(-1) - mu * mu
                zpp = (tl - mu) / var.clamp_min(1e-6).sqrt()      # Min-K%++ token score
                m = tl.numel(); kk = max(1, int(m * k))
                lo = torch.topk(tl, kk, largest=False).indices
                nh = max(1, min(head, n) - 1)
                txt = str(texts[i]).encode("utf-8", "ignore")
                sc[i] = [(-tl).mean().item(), (-tl[:nh]).mean().item(),
                         (-torch.topk(tl, kk, largest=False).values).mean().item(),
                         torch.topk(zpp, kk, largest=False).values.mean().item(),
                         (-tl).sum().item() / max(1, len(zlib.compress(txt))),
                         ent.mean().item(), (lg.argmax(-1) == tgt).float().mean().item(),
                         tl.std().item() if m > 1 else 0.0, float(n)]
                for name, sel in (("head", slice(1, min(head, n))), ("mean", slice(1, n))):
                    out[name][i] = torch.cat([h[r, sel].float().mean(0) for h in hs]).cpu().numpy()
                out["mink"][i] = torch.cat([h[r, 1:n][lo].float().mean(0) for h in hs]).cpu().numpy()
            del o, hs
            i0 += len(idx); done += len(idx); ooms = 0
            if done // 2000 != (done - len(idx)) // 2000:
                el = time.time() - t0
                log(f"  [{tag}] {done}/{N}  {el/done*1000:.0f} ms/file  eta {el/done*(N-done)/60:.1f} min")
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); ooms += 1
            if bs_cap == 1 and tok_budget == 512 and ooms > 3:      # cannot fit even one 512-token file:
                log(f"  [{tag}] OOM at minimum size -> file left at neutral features")   # never loop forever
                i0 += 1; done += 1; ooms = 0
                continue
            if bs_cap == 1:
                tok_budget = max(512, tok_budget // 2)
                if tok_budget == 512 and T > 512:                # last resort: truncate this file
                    enc_all[order[i0]] = enc_all[order[i0]][:512]
            bs_cap = max(1, min(bs_cap, bs) // 2)
            log(f"  [{tag}] OOM -> batch cap {bs_cap}, token budget {tok_budget}")
    bad = ~np.isfinite(sc).all(1)
    for p in POOLS:
        bad |= ~np.isfinite(out[p].astype(np.float32)).all(1)
    if bad.any():                                                 # fp16 overflow guard
        log(f"  [{tag}] {int(bad.sum())} rows non-finite -> zeroed")
        sc[bad] = 0
        for p in POOLS:
            out[p][bad] = 0
    el = time.time() - t0
    log(f"  [{tag}] done {N} files in {el/60:.1f} min ({el/max(1,N)*1000:.0f} ms/file)")
    return out, sc


if __name__ == "__main__":
    import argparse, pandas as pd
    from transformers import AutoTokenizer, AutoModelForCausalLM
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="output prefix; writes <out>_<split>_<pool>.npy")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--tok-budget", type=int, default=16384)
    a = ap.parse_args()
    dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.dtype]
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, device_map="cuda").eval()
    print(f"model={a.model} layers={model.config.num_hidden_layers} hidden={model.config.hidden_size} "
          f"probe_layers={layer_ids(model.config.num_hidden_layers)} vocab={len(tok)}", flush=True)
    for c in a.csv:
        split = os.path.basename(c).replace(".csv", "")
        df = pd.read_csv(c)
        torch.cuda.reset_peak_memory_stats()
        feats, sc = featurize(df["content"].tolist(), tok, model, a.max_len,
                              tok_budget=a.tok_budget, tag=split)
        print(f"  [{split}] peak GPU mem {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)
        for p, X in feats.items():
            np.save(f"{a.out}_{split}_{p}.npy", X)
        np.save(f"{a.out}_{split}_scalars.npy", sc)
        df[["sample_id"] + (["membership"] if "membership" in df else [])].to_csv(
            f"{a.out}_{split}_meta.csv", index=False)
    print("EXTRACT_DONE", flush=True)
