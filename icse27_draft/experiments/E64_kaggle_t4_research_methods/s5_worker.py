"""Target-only feature worker (one per GPU). Everything here comes from the TARGET model; no other model or data.

For each file (first --max-len tokens):
  pass 1  one forward pass, eager attention, all hidden states:
          - per layer, three pooled vectors, randomly projected to --proj dims (same projection on every GPU):
              mean      plain average over tokens
              entropy   average weighted by the model's predictive entropy at each token (uncertain tokens count more)
              syntax    average weighted by SERSEM-style token weights: comments/TODO 10, strings 5,
                        long identifiers (>= 8 chars) 3, other code 1, punctuation and keywords 0.1
          - loss family: loss, Min-K 20%, Min-K++ 20%, zlib ratio, syntax-weighted loss and Min-K++ z,
            mean loss on comment / string / identifier / other tokens
          - loss-curve shape (CAMIA): first/last-64-token loss, slope, running-mean minimum, low-loss fractions,
            loss quantiles
          - attention per layer: mean attention entropy, mass on the previous token, mass on the first token
  pass 2  ReCaLL: loss of the first 256 tokens after a same-language NON-member prefix from train.csv vs without;
          repeat test: loss of the same 256 tokens when they are shown twice (second copy vs first)
  pass 3  renaming: loss after renaming every identifier (>= 4 chars, not a keyword) to v1, v2, ...
  pass 4  GDS: rank-4 LoRA on q_proj and v_proj of every layer (B = 0), one backward pass per file;
          5 statistics of each LoRA_B gradient (L2, L1/L2, max |g|, mean, std)
Writes <out>/shard<k>_{scal,pool,gds}.npy and shard<k>_ids.npy.
"""
import os, re, sys, json, time, zlib, math, argparse, numpy as np, pandas as pd, torch, torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--files", required=True, help="parquet: sample_id, content, lang")
ap.add_argument("--prefixes", required=True, help="json {lang: prefix text} of non-member files")
ap.add_argument("--shard", type=int, required=True); ap.add_argument("--nshards", type=int, required=True)
ap.add_argument("--out", required=True); ap.add_argument("--max-len", type=int, default=512)
ap.add_argument("--proj", type=int, default=1024); ap.add_argument("--passes", default="1,2,3,4")
a = ap.parse_args()
dev = "cuda:0"; T0 = time.time()
log = lambda *x: print(f"[w{a.shard} {(time.time()-T0)/60:6.1f}m]", *x, flush=True)
PASSES = set(a.passes.split(","))

from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16, attn_implementation="eager").to(dev).eval()
for p in model.parameters():
    p.requires_grad_(False)
nL, H = model.config.num_hidden_layers, model.config.hidden_size

df = pd.read_parquet(a.files)
df = df.iloc[a.shard::a.nshards].reset_index(drop=True); N = len(df)
PRE = json.load(open(a.prefixes))
log(f"{N} files, {nL} layers, hidden {H}, passes {sorted(PASSES)}")

# ---------------- token classes (regex, no parser: internet-free and language-light) ----------------
KW = set("""if else for while return func function def class struct enum impl trait fn let mut pub use mod package import
from as in is not and or true false nil null None True False self this new public private protected static final void int
var const type interface go defer chan map range switch case break continue default try catch except finally raise throw
throws extends implements module require end do then elsif unless begin rescue yield lambda match where async await
string bool float double long char byte short boolean println print printf""".split())
CMT = re.compile(r"//[^\n]*|/\*.*?\*/|#[^\n]*|\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?'''", re.S)
STR = re.compile(r"\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'|`[^`]*`")
IDL = re.compile(r"[A-Za-z_][A-Za-z0-9_]{7,}")
IDN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def char_classes(t):
    """per character: 0 other code, 1 comment, 2 string, 3 long identifier"""
    c = np.zeros(len(t), np.int8)
    for m in IDL.finditer(t):
        c[m.start():m.end()] = 3
    for m in STR.finditer(t):
        c[m.start():m.end()] = 2
    for m in CMT.finditer(t):
        c[m.start():m.end()] = 1
    return c


def token_weights(text, offs, ids):
    """SERSEM-style weight and class per token"""
    cc = char_classes(text); w = np.ones(len(offs), np.float32); cls = np.zeros(len(offs), np.int8)
    for i, (s, e) in enumerate(offs):
        if e <= s:
            w[i] = 0.1; continue
        seg = cc[s:e]; k = int(seg.max()) if len(seg) else 0
        cls[i] = k; piece = text[s:e].strip()
        if k == 1:
            w[i] = 10.0
        elif k == 2:
            w[i] = 5.0
        elif k == 3:
            w[i] = 3.0
        elif not any(ch.isalnum() for ch in piece) or piece in KW:
            w[i] = 0.1
    return w, cls


def rename(t):
    seen = {}
    def f(m):
        s = m.group(0)
        if len(s) < 4 or s in KW:
            return s
        if s not in seen:
            seen[s] = f"v{len(seen) + 1}"
        return seen[s]
    return IDN.sub(f, t)


# ---------------- pass 1 ----------------
g = torch.Generator().manual_seed(1234)
Rp = (torch.randn(H, a.proj, generator=g) / math.sqrt(a.proj)).to(dev)       # same projection on every GPU
NS = 33                                                      # scalar features per file in pass 1 (row below)
SC = np.zeros((N, NS + 3 * nL), np.float32)
POOL = np.lib.format.open_memmap(f"{a.out}/shard{a.shard}_pool.npy", mode="w+", dtype=np.float16, shape=(N, 3, nL, a.proj))
qs = np.array([.1, .25, .5, .75, .9])


@torch.no_grad()
def pass1():
    order = sorted(range(N), key=lambda i: -len(df.content[i])); bs = 2
    for b0 in range(0, N, bs):
        idx = order[b0:b0 + bs]; texts = [str(df.content[i]) for i in idx]
        enc = tok(texts, truncation=True, max_length=a.max_len, return_offsets_mapping=True)
        T = max(2, max(len(x) for x in enc["input_ids"]))
        ids = torch.full((len(idx), T), tok.pad_token_id, dtype=torch.long); am = torch.zeros_like(ids)
        for r, x in enumerate(enc["input_ids"]):
            ids[r, :len(x)] = torch.tensor(x); am[r, :len(x)] = 1
        o = model(input_ids=ids.to(dev), attention_mask=am.to(dev), output_hidden_states=True, output_attentions=True, use_cache=False)
        lp = torch.log_softmax(o.logits.float(), -1)
        for r, i in enumerate(idx):
            n = int(am[r].sum())
            if n < 3:
                continue
            t = ids[r, 1:n].to(dev); l = lp[r, :n - 1]; tl = l.gather(1, t[:, None]).squeeze(1)
            p = l.exp(); mu = (p * l).sum(-1); ent = -mu; var = ((p * l * l).sum(-1) - mu * mu).clamp_min(1e-6)
            z = (tl - mu) / var.sqrt(); loss = (-tl).cpu().numpy(); zz = z.cpu().numpy(); m_ = len(loss); k = max(1, int(.2 * m_))
            w, cls = token_weights(texts[r], enc["offset_mapping"][r][:n], enc["input_ids"][r][:n])
            wt, ct = w[1:n], cls[1:n]                                   # weights of predicted tokens
            txt = texts[r].encode("utf-8", "ignore"); pos = np.arange(m_)
            run = np.cumsum(loss) / (pos + 1)
            cl = [float(loss[ct == c].mean()) if (ct == c).any() else float(loss.mean()) for c in (0, 1, 2, 3)]
            row = [loss.mean(), np.sort(loss)[-k:].mean(), np.sort(zz)[:k].mean(), loss.sum() / max(1, len(zlib.compress(txt))),
                   (wt * loss).sum() / wt.sum(), (wt * zz).sum() / wt.sum(), *cl,
                   loss[:64].mean(), loss[-64:].mean(), np.polyfit(pos, loss, 1)[0] if m_ > 2 else 0.0, run.min(), run[-1] - run.min(),
                   (loss < .05).mean(), (loss < .5).mean(), (loss < 1).mean(), (loss > 5).mean(), *np.quantile(loss, qs),
                   ent.mean().item(), loss.std(), float(m_), (ct == 1).mean(), (ct == 2).mean(), (ct == 3).mean(),
                   zz.mean(), zz.std(), (zz < -2).mean()]
            assert len(row) == NS, len(row)
            # attention: per layer mean entropy, previous-token mass, first-token mass (over real tokens)
            att = []
            for A in o.attentions:
                Ar = A[r, :, 1:n, :n].float()                          # heads x queries x keys
                e = -(Ar.clamp_min(1e-9).log() * Ar).sum(-1).mean().item()
                prev = torch.diagonal(Ar, offset=0, dim1=-2, dim2=-1).mean().item()   # query q+1 attends key q
                first = Ar[..., 0].mean().item(); att += [e, prev, first]
            SC[i] = np.r_[np.asarray(row, np.float32), np.asarray(att, np.float32)]
            # pooled hidden states, all layers
            hm = am[r, :n].to(dev).half()
            we = torch.cat([ent[:1], ent]).half()[:n]                   # entropy weight per position
            ws = torch.tensor(w[:n], device=dev).half()
            Hs = torch.stack([h[r, :n] for h in o.hidden_states[1:]])   # nL x n x H
            pm = Hs.mean(1); pe = (Hs * we[None, :, None]).sum(1) / we.sum(); pw = (Hs * ws[None, :, None]).sum(1) / ws.sum()
            P = torch.stack([pm, pe, pw]).float().nan_to_num() @ Rp       # float32: hidden states have huge outlier dims
            POOL[i] = P.clamp(-6e4, 6e4).half().cpu().numpy()
        del o, lp
        if (b0 // bs) % 500 == 0:
            log(f"pass1 {b0}/{N}")


# ---------------- pass 2: ReCaLL + repeat ----------------
R2 = np.zeros((N, 6), np.float32)


@torch.no_grad()
def seq_loss(seqs, starts):
    """mean loss of tokens from position starts[r] onward, batched"""
    T = max(len(s) for s in seqs); ids = torch.full((len(seqs), T), tok.pad_token_id, dtype=torch.long); am = torch.zeros_like(ids)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.tensor(s); am[r, :len(s)] = 1
    lg = model(input_ids=ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits.float()
    out = []
    for r, s in enumerate(seqs):
        n = len(s); st = max(1, starts[r]); l = torch.log_softmax(lg[r, st - 1:n - 1], -1)
        out.append(float(-l.gather(1, ids[r, st:n].to(dev)[:, None]).mean()))
    return out


def pass2():
    pre = {k: tok(v, add_special_tokens=False)["input_ids"][:256] for k, v in PRE.items()}
    for b0 in range(0, N, 4):
        rows = range(b0, min(N, b0 + 4)); seqs, st = [], []
        for i in rows:
            x = tok(str(df.content[i]), add_special_tokens=False, truncation=True, max_length=256)["input_ids"] or [tok.eos_token_id]
            p = pre.get(df.lang[i], next(iter(pre.values())))
            seqs += [x, p + x, x + x]; st += [1, len(p), len(x)]
        ls = seq_loss(seqs, st)
        for j, i in enumerate(rows):
            u, c, rp = ls[3 * j:3 * j + 3]
            R2[i] = [u, c, c - u, c / max(u, 1e-6), rp, rp - u]
        if (b0 // 4) % 500 == 0:
            log(f"pass2 {b0}/{N}")


# ---------------- pass 3: renaming ----------------
R3 = np.zeros((N, 3), np.float32)


def pass3():
    for b0 in range(0, N, 4):
        rows = list(range(b0, min(N, b0 + 4))); seqs = []
        for i in rows:
            t = str(df.content[i])
            for s in (t, rename(t)):
                seqs.append(tok(s, truncation=True, max_length=a.max_len)["input_ids"] or [tok.eos_token_id])
        ls = seq_loss(seqs, [1] * len(seqs))
        for j, i in enumerate(rows):
            o_, r_ = ls[2 * j], ls[2 * j + 1]; R3[i] = [r_, r_ - o_, r_ / max(o_, 1e-6)]
        if (b0 // 4) % 500 == 0:
            log(f"pass3 {b0}/{N}")


# ---------------- pass 4: GDS (LoRA_B gradient statistics) ----------------
class LoRAB(nn.Module):
    def __init__(self, base, r=4, seed=0):
        super().__init__(); self.base = base
        gg = torch.Generator().manual_seed(seed)
        self.A = (torch.randn(r, base.in_features, generator=gg) / math.sqrt(base.in_features)).to(dev)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))

    def forward(self, x):
        return self.base(x) + ((x.float() @ self.A.t()) @ self.B.t()).to(x.dtype)


GD = None


def pass4():
    global GD
    layers = next(m for _, m in model.named_modules() if isinstance(m, nn.ModuleList) and len(m) == nL)
    mods = []
    for li, layer in enumerate(layers):
        for nm in ("q_proj", "v_proj"):
            par = next((m for _, m in layer.named_modules() if hasattr(m, nm) and isinstance(getattr(m, nm), nn.Linear)), None)
            if par is not None:
                lb = LoRAB(getattr(par, nm), seed=li * 2 + (nm == "v_proj")); setattr(par, nm, lb); mods.append(lb)
    log(f"GDS: {len(mods)} LoRA_B matrices")
    GD = np.zeros((N, 5 * len(mods)), np.float32)
    for i in range(N):
        x = tok(str(df.content[i]), truncation=True, max_length=a.max_len, return_tensors="pt")["input_ids"].to(dev)
        if x.shape[1] < 3:
            continue
        loss = model(input_ids=x, labels=x, use_cache=False).loss.float()
        for m in mods:
            m.B.grad = None
        loss.backward(); st = []
        for m in mods:
            gg = m.B.grad.float(); l2 = gg.norm().item()
            st += [l2, gg.abs().sum().item() / (l2 * gg.numel() ** .5 + 1e-12), gg.abs().max().item(), gg.mean().item(), gg.std().item()]
        GD[i] = np.nan_to_num(np.asarray(st, np.float32), posinf=0, neginf=0)
        if i % 2000 == 0:
            log(f"pass4 {i}/{N}")


if "1" in PASSES:
    pass1(); POOL.flush(); log("pass1 done")
if "2" in PASSES:
    pass2(); log("pass2 done")
if "3" in PASSES:
    pass3(); log("pass3 done")
if "4" in PASSES:
    pass4(); log("pass4 done")
np.save(f"{a.out}/shard{a.shard}_scal.npy", np.nan_to_num(np.concatenate([SC, R2, R3], 1), posinf=0, neginf=0))
if GD is not None:
    np.save(f"{a.out}/shard{a.shard}_gds.npy", GD)
np.save(f"{a.out}/shard{a.shard}_ids.npy", df.sample_id.values.astype(str))
log("WORKER_DONE")
