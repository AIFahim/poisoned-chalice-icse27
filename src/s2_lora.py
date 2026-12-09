"""Stage 2, solution S2: LoRA-adapt the TARGET model itself into a membership classifier at runtime.

Stage 1's only step-change lever was adapting the backbone (frozen-probe AUC 0.870 -> 0.909).
In Stage 2 we can't ship a tuned backbone (the target is unknown), so we adapt the target in the
notebook, under a wall-clock budget, and fall back to the frozen probe if anything goes wrong.

Shape-agnostic by construction (rule 02):
  * LoRA targets = every distinct nn.Linear leaf name inside the decoder's layer stack, discovered
    by finding the ModuleList whose length is num_hidden_layers; no q_proj/c_fc names hardcoded.
  * The head reads a masked mean of the last hidden state, so no AutoModelForSequenceClassification
    support (or pad-token plumbing) is needed for the architecture.
  * 4-bit only when bf16/fp16 weights would not leave room for training on this GPU.
Budget: training stops at `budget_s`; the best checkpoint by AUC on the selection rows is kept in
CPU memory, so a timeout still returns the best model seen so far.
"""
import time, math, numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score


LAYER_ATTRS = ("num_hidden_layers", "n_layer", "num_layers", "n_layers")
WIDTH_ATTRS = ("hidden_size", "n_embd", "d_model", "hidden_dim", "dim", "embed_dim")
CONTEXT_ATTRS = ("max_position_embeddings", "n_positions", "n_ctx", "seq_length", "max_seq_len", "max_sequence_length")


def text_config(model):
    """The config that holds the decoder's depth and width: the model's own config, or its text sub-config
    for checkpoints that nest it (multimodal-style configs), so an unusual held-out target still loads."""
    cfg = model.config
    if all(getattr(cfg, a, None) is None for a in LAYER_ATTRS) and hasattr(cfg, "get_text_config"):
        try:
            cfg = cfg.get_text_config()
        except Exception:
            pass
    return cfg


def _cfg_int(cfg, attrs):
    for a in attrs:
        v = getattr(cfg, a, None)
        if isinstance(v, int) and v > 0:
            return a, v
    return None, None


def decoder_layers(model):
    """The decoder's layer stack: the ModuleList whose length is the configured layer count (as before);
    if the config names the count differently or not at all, the longest ModuleList of identical blocks."""
    _, nL = _cfg_int(text_config(model), LAYER_ATTRS)
    lists = [(name, mod) for name, mod in model.named_modules() if isinstance(mod, nn.ModuleList) and len(mod) > 0]
    for name, mod in lists:
        if nL is not None and len(mod) == nL:
            return name, mod
    same = [(n, m) for n, m in lists if len(m) >= 2 and len({type(c) for c in m}) == 1]
    if same:
        return max(same, key=lambda x: (len(x[1]), sum(p.numel() for p in x[1].parameters())))
    raise RuntimeError("could not locate decoder layer stack")


def set_layer_count(model, k):
    """Record the new depth wherever the config keeps it, and trim per-layer config lists to match."""
    tc = text_config(model)
    for a in LAYER_ATTRS:
        if isinstance(getattr(tc, a, None), int):
            setattr(tc, a, k)
    for attr in ("layer_types",):                      # per-layer config lists must match the new depth
        if isinstance(getattr(tc, attr, None), list):
            setattr(tc, attr, getattr(tc, attr)[:k])


def model_device(model):
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def vocab_limit(model):
    """Number of rows of the input embedding (token ids must be below it)."""
    try:
        return int(model.get_input_embeddings().weight.shape[0])
    except Exception:
        _, v = _cfg_int(text_config(model), ("vocab_size", "n_vocab", "padded_vocab_size"))
        return v


def lora_targets(model):
    lname, layers = decoder_layers(model)
    leaves = set()
    for n, m in layers[0].named_modules():
        if isinstance(m, nn.Linear) or m.__class__.__name__ in ("Linear4bit", "Linear8bitLt"):
            leaves.add(n.split(".")[-1])
    return sorted(leaves)


def load_for_training(path, dtype, device="cuda:0", depth=1.0, log=print):
    """Load on CPU, keep the first `depth` of the decoder, then move to `device`.

    Truncating BEFORE the move means a 7B target needs only ~7GB on the card at depth 0.5, so it
    still fits a 16GB T4 without bitsandbytes (absent on the Kaggle image: measured)."""
    _lb = globals().get("load_backbone")
    if _lb is None:
        from s2_extract import load_backbone as _lb
    m = _lb(path, dtype=dtype, low_cpu_mem_usage=True)

    def truncate(k, why):
        lname, layers = decoder_layers(m); nL = len(layers)
        if k >= nL:
            return
        parent = m.get_submodule(lname.rsplit(".", 1)[0]) if "." in lname else m
        setattr(parent, lname.rsplit(".", 1)[-1], nn.ModuleList(list(layers)[:k]))
        set_layer_count(m, k)
        log(f"[lora] truncated decoder to {k}/{nL} layers ({why})")

    if depth < 1.0:
        try:
            truncate(max(1, round(len(decoder_layers(m)[1]) * depth)), f"depth {depth}")
        except RuntimeError as e:                      # unknown layout: keep the whole model
            log(f"[lora] cannot truncate ({e}); using all layers")
    if isinstance(getattr(m, "lm_head", None), nn.Module):   # never used by the classifier; saves V*H memory
        m.lm_head = nn.Identity()
    need = sum(p.numel() * p.element_size() for p in m.parameters())
    if torch.device(device).type == "cuda":
        free = torch.cuda.mem_get_info(torch.device(device))[0]
        if need > 0.6 * free:                          # a very large target: keep fewer layers so training fits
            try:
                _, layers = decoder_layers(m)
                per = sum(p.numel() * p.element_size() for p in layers[0].parameters())
                rest = need - sum(p.numel() * p.element_size() for p in layers.parameters())
                k = int((0.6 * free - rest) // max(per, 1))
                if 1 <= k < len(layers):
                    truncate(k, f"{need/2**30:.0f} GiB of weights for {free/2**30:.0f} GiB free on the GPU")
                    need = sum(p.numel() * p.element_size() for p in m.parameters())
            except RuntimeError:
                pass
        if need > 0.85 * free:
            raise RuntimeError(f"model needs {need/2**30:.1f}GiB > 80% of free {free/2**30:.1f}GiB on {device}")
    m.to(device)
    fl = [p for p in m.parameters() if p.is_floating_point()]
    odd = [p for p in fl if p.dtype != dtype]
    plain = len(fl) == len(list(m.parameters()))       # quantised models (integer weights) are left as they load
    if plain and odd and sum(p.numel() for p in odd) > 0.5 * sum(p.numel() for p in fl):
        # custom code sometimes ignores the dtype argument (most weights are then in another precision): cast the
        # parameters only; buffers such as rotary tables keep theirs, and models that load as asked are untouched
        for p in odd:
            p.data = p.data.to(dtype)
        log(f"[lora] cast {len(odd)} parameters to {dtype}")
    log(f"[lora] {type(m).__name__} on {device}: {need/2**30:.1f}GiB weights ({dtype})")
    return m, False


class LoRALinear(nn.Module):
    """y = base(x) + (alpha/r) * B(A(dropout(x))). Built in so the entry does not depend on peft
    (peft fails to import on the Kaggle image: torchao version conflict, measured)."""
    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base; self.r = r; self.scale = alpha / r; self.drop = nn.Dropout(dropout)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        z = (self.drop(x).to(self.lora_A.dtype) @ self.lora_A.t()) @ self.lora_B.t()
        return y + (self.scale * z).to(y.dtype)


def add_lora(model, targets, r, alpha, dropout=0.05):
    for p in model.parameters():
        p.requires_grad_(False)
    _, layers = decoder_layers(model); n = 0
    for layer in layers:
        for name, mod in list(layer.named_modules()):
            for cname, child in list(mod.named_children()):
                if cname in targets and isinstance(child, nn.Linear):
                    setattr(mod, cname, LoRALinear(child, r, alpha, dropout)); n += 1
    return n


class LoRAAny(nn.Module):
    """LoRA around any module that acts as a linear map on its first input (transformers' Conv1D, custom
    linear classes of remote-code models, quantised linears ...): y = base(x, ...) + (alpha/r) * B(A(dropout(x)))."""
    def __init__(self, base, d_in, d_out, r, alpha, dropout, dev):
        super().__init__()
        self.base = base; self.r = r; self.scale = alpha / r; self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(r, d_in, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(d_out, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, *args, **kwargs):
        y = self.base(*args, **kwargs)
        x = args[0] if args else next(v for v in kwargs.values() if torch.is_tensor(v))
        z = (self.drop(x).to(self.lora_A.dtype) @ self.lora_A.t()) @ self.lora_B.t()
        return y + (self.scale * z).to(y.dtype)


def add_lora_generic(model, call, r, alpha, dropout=0.05):
    """Wrap every leaf module in the decoder stack that behaves as a linear map, found by watching one forward
    pass: its first input and its output are float tensors of widths d_in / d_out, and it holds a 2-D weight of
    shape (d_out, d_in) or (d_in, d_out). Returns the number wrapped."""
    for p in model.parameters():
        p.requires_grad_(False)
    _, layers = decoder_layers(model)
    seen, hooks = {}, []
    for name, mod in layers.named_modules():
        if list(mod.children()) or isinstance(mod, (nn.Embedding, LoRALinear, LoRAAny)):
            continue
        shapes = {tuple(p.shape) for p in mod.parameters(recurse=False) if p.dim() == 2 and p.is_floating_point()}
        named_linear = "linear" in type(mod).__name__.lower()
        if not shapes and not named_linear:
            continue
        def hook(m, args, out, name=name, shapes=shapes, named_linear=named_linear):
            x = args[0] if args else None
            if torch.is_tensor(x) and x.is_floating_point() and torch.is_tensor(out) and out.is_floating_point() \
                    and x.dim() >= 2 and out.shape[:-1] == x.shape[:-1]:
                d_in, d_out = x.shape[-1], out.shape[-1]
                if (d_out, d_in) in shapes or (d_in, d_out) in shapes or named_linear:
                    seen[name] = (d_in, d_out)
        hooks.append(mod.register_forward_hook(hook))
    try:
        with torch.no_grad():
            call()
    finally:
        for h in hooks:
            h.remove()
    done = []
    for name, (d_in, d_out) in seen.items():
        parent_name, _, cname = name.rpartition(".")
        parent = layers.get_submodule(parent_name) if parent_name else layers
        child = getattr(parent, cname)
        dev = next(iter(list(child.parameters()) + list(child.buffers()))).device
        setattr(parent, cname, LoRAAny(child, d_in, d_out, r, alpha, dropout, dev)); done.append((parent, cname, child))
    def undo():
        for parent, cname, child in done:
            setattr(parent, cname, child)
    return len(done), undo


_CALLS = [  # ways to call a model, most informative first; the first that works is kept for the whole run
    lambda b, ids, am: b(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False),
    lambda b, ids, am: b(input_ids=ids, attention_mask=am, output_hidden_states=True),
    lambda b, ids, am: b(input_ids=ids, attention_mask=am),
    lambda b, ids, am: b(input_ids=ids),
    lambda b, ids, am: b(ids),
]


def call_model(base, ids, am, state):
    """base(...) with the first call form the model accepts (standard models: the first one, as before)."""
    if "mode" in state:
        return _CALLS[state["mode"]](base, ids, am)
    first = None
    for i, f in enumerate(_CALLS):
        try:
            o = f(base, ids, am)
            state["mode"] = i
            return o
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:
            first = first or e
    raise first


def _first_tensor(o):
    if torch.is_tensor(o):
        return o
    if isinstance(o, (tuple, list)) and o and torch.is_tensor(o[0]):
        return o[0]
    return None


class Clf(nn.Module):
    def __init__(self, base, H, pool="mean", state=None):
        super().__init__(); self.base = base; self.head = nn.Linear(H, 1); self.pool = pool
        self.norm = nn.LayerNorm(H)                       # hidden states have outlier dims; normalise before the head
        self.state = state if state is not None else {}; self._cap = []; self._want = True
        try:                                              # fallback source of hidden states: the last decoder layer
            last = decoder_layers(base)[1][-1]
            self._hook = last.register_forward_hook(lambda m, a, out: self._cap.append(_first_tensor(out)) if self._want else None)
        except Exception:
            self._hook = None

    def hidden(self, ids, am):
        """Last hidden state: o.hidden_states[-1] whenever the model returns it (all standard models, as before);
        otherwise the output of the last decoder layer, captured by the hook."""
        self._cap.clear()
        o = call_model(self.base, ids, am, self.state)
        hs = getattr(o, "hidden_states", None) if not isinstance(o, (tuple, list, torch.Tensor)) else None
        if hs:
            self._want = False; self._cap.clear()          # standard model: hidden states come with the output
            return hs, hs[-1]
        cap = self._cap[-1] if self._cap else None
        if cap is None:
            cap = getattr(o, "last_hidden_state", None)
        if cap is None:
            raise RuntimeError("the model returned no hidden states")
        return None, cap

    def embed(self, ids, am):
        """mean-pooled hidden states at 4 relative depths of the adapted stack (for the ft-probe)"""
        o = self.base(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False)
        m = am.unsqueeze(-1).float(); hs = o.hidden_states; L = len(hs) - 1
        ks = sorted({max(1, min(L, round(L * f))) for f in (0.25, 0.5, 0.75, 1.0)})
        return torch.cat([(hs[k].float() * m).sum(1) / m.sum(1).clamp_min(1) for k in ks], -1)

    def forward(self, ids, am):
        hs, h = self.hidden(ids, am)
        m = am.unsqueeze(-1).float()
        if self.pool == "mid" and hs:                     # mean of a middle layer (probes peak mid-depth)
            h = hs[len(hs) // 2]
        h = h.float()
        if self.pool == "last":
            idx = am.sum(1) - 1
            v = h[torch.arange(h.shape[0], device=h.device), idx]
        else:
            v = (h * m).sum(1) / m.sum(1).clamp_min(1)
        return self.head(self.norm(v)).squeeze(-1)


def _batches(enc, idx, bs, pad):
    for b in range(0, len(idx), bs):
        j = idx[b:b + bs]; T = max(2, max(len(enc[i]) for i in j))
        ids = torch.full((len(j), T), pad, dtype=torch.long); am = torch.zeros((len(j), T), dtype=torch.long)
        for r, i in enumerate(j):
            ids[r, :len(enc[i])] = torch.tensor(enc[i]); am[r, :len(enc[i])] = 1
        yield j, ids, am


def train_lora(path, tok, tr_texts, ytr, sel_texts, ysel, budget_s, max_len=512, rank=64, lr=1e-4,
               bs=4, accum=4, eval_every=400, dtype=torch.bfloat16, log=print, seed=0, head_only=False, pool="mean", depth=1.0, grad_ckpt=True, max_steps=None, device="cuda:0", epochs=1, hardneg=0.0, train_chunk="first", score_chunks=1,
               pseudo_texts=None, pseudo_frac=0.10, pseudo_from=2, init_state=None, skip_train=False, abort_below=None):
    """returns score(texts)->np.array and a summary dict.

    abort_below  : stop at the FIRST evaluation if selection AUC is below this; info["aborted"] is set so the
                   caller can retry with another seed (runs either take off by ~1k steps or stay stuck, measured)

    hardneg      : extra loss weight on negatives scoring above the running 90th percentile of negative
                   logits (aims the classifier at the 1%-FPR region that the novelty half of the metric reads)
    train_chunk  : "first" = first max_len tokens; "random" = a random max_len window of the first
                   4*max_len tokens each time a file is visited (whole-file coverage + augmentation)
    score_chunks : average the logit over up to this many consecutive max_len windows per file
    """
    t_start = time.time()
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    _enc = globals().get("encode_texts"); _pad = globals().get("pad_id")
    if _enc is None:
        from s2_extract import encode_texts as _enc, pad_id as _pad
    base, q4 = load_for_training(path, dtype, device, depth, log)
    dev = model_device(base); dt = dev.type
    state = {}                                          # how this model is called (see call_model)

    def clip_ids(enc, V):                               # ids the embedding cannot hold would crash the GPU
        if V is None:
            return enc
        fb = pad if pad < V else 0
        return [[i if 0 <= i < V else fb for i in e] for e in enc]

    def probe_call(b):
        ids = torch.tensor([clip_ids(_enc(tok, ["def add(a, b):\n    return a + b"], 32), vocab_limit(b))[0] or [0, 0]],
                           device=model_device(b))
        with torch.no_grad(), torch.autocast(dt, dtype=dtype, enabled=dtype != torch.float32):
            return call_model(b, ids, torch.ones_like(ids), state)

    pad = _pad(tok)
    try:                                                # does the (truncated) model run at all?
        probe_call(base)
    except Exception as e:
        if depth >= 1.0:
            raise
        log(f"[lora] the truncated model does not run ({type(e).__name__}: {str(e)[:120]}); reloading it whole")
        del base; state.clear(); torch.cuda.empty_cache() if dt == "cuda" else None
        base, q4 = load_for_training(path, dtype, device, 1.0, log); dev = model_device(base)
        probe_call(base)
    V = vocab_limit(base)
    if pad >= (V or pad + 1):
        pad = 0
    _, ctx = _cfg_int(text_config(base), CONTEXT_ATTRS)
    if ctx is not None and 16 <= ctx < max_len:
        log(f"[lora] model context is {ctx} tokens: inputs cut to {ctx} instead of {max_len}")
        max_len = ctx
    with torch.random.fork_rng(devices=[]):            # leaves the random stream (LoRA/head init) as before
        tmp = Clf(base, 1, pool, dict(state))           # width of the hidden states the classifier will read
    with torch.no_grad(), torch.autocast(dt, dtype=dtype, enabled=dtype != torch.float32):
        ids0 = torch.arange(4, device=dev).clamp(max=(V or 4) - 1)[None]
        H = tmp.hidden(ids0, torch.ones_like(ids0))[1].shape[-1]
    if tmp._hook is not None:
        tmp._hook.remove()
    del tmp
    try:
        tg = lora_targets(base)
        nlo = 0 if head_only else add_lora(base, tg, rank, 2 * rank)      # LoRA weights are fp32 masters
    except RuntimeError as e:                           # no recognisable layer stack
        log(f"[lora] {e}"); tg, nlo = [], 0
    if nlo == 0 and not head_only:                      # no nn.Linear: any layer that acts as a linear map
        try:
            nlo, undo = add_lora_generic(base, lambda: probe_call(base), rank, 2 * rank)
            tg = f"{nlo} linear-like layers (not nn.Linear)"
            if nlo:
                try:
                    probe_call(base)
                except Exception as e:
                    log(f"[lora] model fails with the LoRA layers ({type(e).__name__}: {str(e)[:120]}); removing them")
                    undo(); nlo = 0
        except RuntimeError as e:
            log(f"[lora] {e}"); nlo = 0
    if nlo == 0 and not head_only:
        log("[lora] no layer can carry LoRA: training the classifier head on the target's hidden states instead")
        head_only = True; abort_below = None
    if head_only:
        for p_ in base.parameters():
            p_.requires_grad_(False)
        grad_ckpt = False
    if grad_ckpt:
        try:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            try:
                base.enable_input_require_grads()
            except Exception:
                pass
        except Exception as e:
            log(f"[lora] gradient checkpointing not available ({type(e).__name__}); training without it")
    log(f"[lora] targets={tg}  wrapped {nlo} linears  q4={q4}")
    model = Clf(base, H, pool, state).to(dev)
    model.head.float(); model.norm.float()
    if init_state is not None:                       # resume from / score with a saved LoRA+head state
        missing = model.load_state_dict({k: v.to(dev) for k, v in init_state.items()}, strict=False)
        log(f"[lora] loaded init state ({len(init_state)} tensors; unexpected={len(missing.unexpected_keys)})")
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(("head", "norm"))], "lr": lr},
              {"params": list(model.head.parameters()) + list(model.norm.parameters()), "lr": lr * 10}]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=0.0)
    span = max_len * (4 if train_chunk == "random" else 1)
    enc_tr = clip_ids(_enc(tok, tr_texts, span), V)
    from collections import deque
    neg_hist = deque(maxlen=2000)
    enc_se = clip_ids(_enc(tok, sel_texts, max_len), V)
    ytr_t = torch.tensor(np.asarray(ytr, np.float32))
    per_epoch = math.ceil(len(enc_tr) / (bs * accum)); n_steps = per_epoch * epochs
    total = [n_steps]            # re-estimated from measured step time so the LR decays within the budget
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * max(0.05, 1 - s / total[0]))
    lf = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16 and dt == "cuda"))   # T4: fp16 needs loss scaling

    @torch.no_grad()
    def predict(enc):
        model.eval(); out = np.zeros(len(enc), np.float32)
        idx = sorted(range(len(enc)), key=lambda i: len(enc[i]))
        for j, ids, am in _batches(enc, idx, bs * 4, pad):
            with torch.autocast(dt, dtype=dtype, enabled=dtype != torch.float32):
                out[j] = model(ids.to(dev), am.to(dev)).float().cpu().numpy()
        model.train(); return np.nan_to_num(out)

    best = (-1, None, 0); step = 0; hist = []; run_loss = []; aborted = False
    model.train(); t_train = time.time()
    stop = skip_train
    if skip_train:
        best = (float("nan"), {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                               if "lora_" in k or k.startswith(("head", "norm"))}, 0)
    for ep in range(0 if skip_train else epochs):
        if pseudo_texts is not None and ep == pseudo_from and ep > 0 and not stop:
            # self-training on the (unlabeled) evaluation files: adapt to the Stage 2 file distribution
            enc_ps = clip_ids(_enc(tok, pseudo_texts, span), V)
            zp = predict([e[:max_len] for e in enc_ps]); k = int(len(zp) * pseudo_frac)
            o = np.argsort(zp); pick = np.concatenate([o[:k], o[-k:]])
            enc_tr = list(enc_tr) + [enc_ps[i] for i in pick]
            ytr_t = torch.cat([ytr_t, torch.tensor(np.r_[np.zeros(k), np.ones(k)].astype(np.float32))])
            log(f"[lora] self-training: +{2*k} pseudo-labelled evaluation files from epoch {ep}")
            n_steps += math.ceil(2 * k / (bs * accum)) * (epochs - ep); total[0] = min(total[0], n_steps)
        perm_ep = rng.permutation(len(enc_tr))
        for b0 in range(0, len(enc_tr), bs * accum):
            chunk = perm_ep[b0:b0 + bs * accum]
            if train_chunk == "random":
                view = {}
                for i in chunk:
                    e = enc_tr[i]; st = rng.randint(0, max(1, len(e) - max_len + 1)); view[i] = e[st:st + max_len]
            else:
                view = enc_tr
            for j, ids, am in _batches(view, list(chunk), bs, pad):
                with torch.autocast(dt, dtype=dtype, enabled=dtype != torch.float32):
                    z = model(ids.to(dev), am.to(dev))
                yy = ytr_t[j].to(dev); zf = z.float()
                if hardneg > 0:
                    with torch.no_grad():
                        for v in zf[yy == 0].tolist():
                            neg_hist.append(v)
                        if len(neg_hist) > 200:
                            q = float(np.quantile(np.asarray(neg_hist), 0.90))
                            wts = 1 + hardneg * ((yy == 0).float() * torch.sigmoid((zf - q) / 0.5))
                        else:
                            wts = torch.ones_like(zf)
                    loss = (nn.functional.binary_cross_entropy_with_logits(zf, yy, reduction="none") * wts).mean() * len(j) / len(chunk)
                else:
                    loss = lf(zf, yy) * len(j) / len(chunk)
                scaler.scale(loss).backward(); run_loss.append(loss.item() * len(chunk) / len(j))
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            el = time.time() - t_start
            if step == 30:
                sps = (time.time() - t_train) / step
                total[0] = max(100, min(n_steps, int(step + (budget_s - el) / sps)))
                log(f"[lora] {sps:.2f} s/step -> schedule over {total[0]} of {n_steps} steps ({epochs} epochs)")
            last = step >= n_steps or (max_steps is not None and step >= max_steps) or b0 + bs * accum >= len(enc_tr)
            if step % eval_every == 0 or last or el > budget_s:
                s = predict(enc_se); auc = roc_auc_score(ysel, s); hist.append((step, round(auc, 4), round(el / 60, 1)))
                log(f"[lora] step {step}/{n_steps} loss {np.mean(run_loss[-200:]):.4f} sel AUC {auc:.4f}  {el/60:.1f} min  "
                    f"{(time.time()-t_train)/step:.2f} s/step")
                if auc > best[0]:
                    best = (auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                                  if "lora_" in k or k.startswith(("head", "norm"))}, step)
                if el > budget_s:
                    log("[lora] wall-clock budget reached -> stopping"); stop = True
                if abort_below is not None and len(hist) == 1 and auc < abort_below:
                    log(f"[lora] stuck start: sel AUC {auc:.4f} < {abort_below} at step {step} -> abort"); stop = aborted = True
            if stop or (max_steps is not None and step >= max_steps):
                break

        if stop or (max_steps is not None and step >= max_steps):
            break
    model.load_state_dict(best[1], strict=False)
    log(f"[lora] best sel AUC {best[0]:.4f} at step {best[2]}")

    def score(texts):
        if score_chunks <= 1:
            return predict(clip_ids(_enc(tok, texts, max_len), V))
        full = clip_ids(_enc(tok, texts, max_len * score_chunks), V)
        pieces, owner = [], []
        for i, e in enumerate(full):
            for c in range(0, max(1, len(e)), max_len):
                if c == 0 or len(e) - c >= 32:               # skip tiny tail windows
                    pieces.append(e[c:c + max_len]); owner.append(i)
        z = predict(pieces); owner = np.asarray(owner)
        return np.bincount(owner, weights=z, minlength=len(full)) / np.maximum(1, np.bincount(owner, minlength=len(full)))
    @torch.no_grad()
    def embed(texts):
        model.eval(); enc = clip_ids(_enc(tok, texts, max_len), V)
        out = None; idx = sorted(range(len(enc)), key=lambda i: len(enc[i]))
        for j, ids, am in _batches(enc, idx, bs * 4, pad):
            with torch.autocast(dt, dtype=dtype, enabled=dtype != torch.float32):
                e = model.embed(ids.to(dev), am.to(dev)).float().cpu().numpy()
            if out is None:
                out = np.zeros((len(enc), e.shape[1]), np.float16)
            out[j] = e
        return out
    return score, dict(best_auc=best[0], best_step=best[2], steps=step, n_steps=n_steps, hist=hist, aborted=aborted,
                       head_only=head_only, n_lora=nlo, max_len=max_len,
                       minutes=round((time.time() - t_start) / 60, 1), q4=q4, embed=embed, state=best[1])


def train_lora_dp(path, tok, tr_texts, ytr, sel_texts, ysel, budget_s, devices=("cuda:0", "cuda:1"), max_len=512,
                  rank=64, lr=3e-5, bs=4, accum=4, eval_every=300, dtype=torch.float16, log=print, seed=0,
                  depth=0.5, epochs=2, hardneg=0.0, train_chunk="first", score_chunks=1, grad_ckpt="auto", abort_below=None):
    """ONE LoRA classifier trained data-parallel over several GPUs (threads, manual all-reduce).

    Why: on Kaggle T4x2 a single-GPU LoRA reaches ~1.1 epochs in the budget (measured, entry v3),
    while 3 epochs scored LB 0.670 vs 0.603. Two independent seeds (the per-GPU default) spend the
    second card on a second under-trained model; data-parallel spends it on more epochs of one.
    Each step: every replica runs forward/backward on its share of the batch; gradients of the
    trainable (LoRA + head) parameters are summed onto replica 0, checked for overflow (dynamic loss
    scale for fp16), clipped, stepped, and the updated weights are copied back to the others.
    """
    import threading
    from collections import deque
    t_start = time.time(); rng = np.random.RandomState(seed)
    reps = []
    for d in devices:
        torch.manual_seed(seed)                       # identical LoRA/head init on every replica
        base, _ = load_for_training(path, dtype, d, depth, log)
        tg = lora_targets(base); add_lora(base, tg, rank, 2 * rank)
        if grad_ckpt is True:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.enable_input_require_grads()
        m = Clf(base, text_config(base).hidden_size, "mean").to(d); m.head.float(); m.norm.float(); m.train()
        reps.append(m)
    trainable = [[p for p in m.parameters() if p.requires_grad] for m in reps]
    for ps in trainable[1:]:                           # belt and braces: start bit-identical
        for p, q in zip(ps, trainable[0]):
            p.data.copy_(q.data.to(p.device))
    m0 = reps[0]
    names = [n for n, p in m0.named_parameters() if p.requires_grad]
    groups = [{"params": [p for n, p in m0.named_parameters() if p.requires_grad and not n.startswith(("head", "norm"))], "lr": lr},
              {"params": list(m0.head.parameters()) + list(m0.norm.parameters()), "lr": lr * 10}]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=0.0)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    span = max_len * (4 if train_chunk == "random" else 1)
    enc_tr = tok([str(t) for t in tr_texts], truncation=True, max_length=span)["input_ids"]
    enc_se = tok([str(t) for t in sel_texts], truncation=True, max_length=max_len)["input_ids"]
    ytr_t = torch.tensor(np.asarray(ytr, np.float32))
    # global batch = bs*accum, the SAME as single-GPU training, split across the replicas: each step is ~n x
    # faster with identical optimisation (k02 doubled the batch instead and lost: half the updates per epoch)
    n = len(devices); step_rows = bs * accum
    per_epoch = math.ceil(len(enc_tr) / step_rows); n_steps = per_epoch * epochs; total = [n_steps]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * max(0.05, 1 - s / total[0]))
    scale = [2.0 ** 12 if dtype == torch.float16 else 1.0]; good = [0]
    neg_hist = deque(maxlen=2000); losses = deque(maxlen=200)
    log(f"[lora-dp] {n} replicas, {step_rows} rows/step, {per_epoch} steps/epoch, targets={tg}, grad_ckpt={grad_ckpt}")

    ckpt_on = [grad_ckpt is True]

    def enable_ckpt():
        for m in reps:
            m.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            m.base.enable_input_require_grads()
        ckpt_on[0] = True

    def fwd_bwd(r, rows, view, out_loss, errs):
        try:
            _fwd_bwd(r, rows, view, out_loss)
        except Exception as e:                       # surfaced to the main thread (threads swallow errors)
            errs[r] = e

    def _fwd_bwd(r, rows, view, out_loss):
        m = reps[r]; d = devices[r]; tot = 0.0
        for j, ids, am in _batches(view, rows, bs, pad):
            with torch.autocast("cuda", dtype=dtype):
                z = m(ids.to(d), am.to(d))
            yy = ytr_t[j].to(d); zf = z.float()
            w = torch.ones_like(zf)
            if hardneg > 0 and len(neg_hist) > 200:
                q = float(np.quantile(np.asarray(neg_hist), 0.90))
                w = 1 + hardneg * ((yy == 0).float() * torch.sigmoid((zf.detach() - q) / 0.5))
            l = (nn.functional.binary_cross_entropy_with_logits(zf, yy, reduction="none") * w).sum() / step_rows
            (l * scale[0]).backward(); tot += float(l)
            if hardneg > 0:
                for v in zf[yy == 0].detach().tolist():
                    neg_hist.append(v)
        out_loss[r] = tot

    @torch.no_grad()
    def predict(enc):
        for m in reps:
            m.eval()
        out = np.zeros(len(enc), np.float32); idx = sorted(range(len(enc)), key=lambda i: len(enc[i]))
        shards = [idx[r::n] for r in range(n)]

        def work(r):
            with torch.no_grad():                      # grad mode is thread-local: the decorator does not reach here
                for j, ids, am in _batches(enc, shards[r], bs * 4, pad):
                    with torch.autocast("cuda", dtype=dtype):
                        out[j] = reps[r](ids.to(devices[r]), am.to(devices[r])).float().cpu().numpy()
        th = [threading.Thread(target=work, args=(r,)) for r in range(n)]
        [t.start() for t in th]; [t.join() for t in th]
        for m in reps:
            m.train()
        return np.nan_to_num(out)

    best = (-1, None, 0); step = 0; hist = []; t_train = time.time(); stop = False; aborted = False
    perms = [rng.permutation(len(enc_tr)) for _ in range(epochs)]
    for ep in range(epochs):
        for b0 in range(0, len(enc_tr), step_rows):
            rows = perms[ep][b0:b0 + step_rows]
            if train_chunk == "random":
                view = {}
                for i in rows:
                    e = enc_tr[i]; st = rng.randint(0, max(1, len(e) - max_len + 1)); view[i] = e[st:st + max_len]
            else:
                view = enc_tr
            while True:
                out_loss = [0.0] * n; errs = [None] * n
                th = [threading.Thread(target=fwd_bwd, args=(r, list(rows[r::n]), view, out_loss, errs)) for r in range(n)]
                [t.start() for t in th]; [t.join() for t in th]
                bad = [e for e in errs if e is not None]
                if not bad:
                    break
                if isinstance(bad[0], torch.cuda.OutOfMemoryError) and not ckpt_on[0]:
                    # gradient checkpointing off is ~1.3x faster; turn it on only when memory demands it
                    for ps in trainable:
                        for p in ps:
                            p.grad = None
                    torch.cuda.empty_cache(); enable_ckpt()
                    log("[lora-dp] OOM without gradient checkpointing -> enabling it and retrying the step")
                    continue
                raise bad[0]
            # all-reduce onto replica 0, overflow check, unscale, clip, step, broadcast
            finite = True
            for k, p0 in enumerate(trainable[0]):
                g = p0.grad if p0.grad is not None else torch.zeros_like(p0)
                for r in range(1, n):
                    gr = trainable[r][k].grad
                    if gr is not None:
                        g = g + gr.to(p0.device)
                p0.grad = g / scale[0]
                if finite and not torch.isfinite(p0.grad).all():
                    finite = False
            if finite:
                torch.nn.utils.clip_grad_norm_(trainable[0], 1.0); opt.step(); sched.step()
                good[0] += 1
                if dtype == torch.float16 and good[0] % 500 == 0:
                    scale[0] *= 2
            else:
                scale[0] /= 2; good[0] = 0
            opt.zero_grad(set_to_none=True)
            for r in range(1, n):
                for p, q in zip(trainable[r], trainable[0]):
                    p.data.copy_(q.data.to(p.device), non_blocking=True); p.grad = None
            losses.append(sum(out_loss))
            step += 1; el = time.time() - t_start
            if step == 20:
                sps = (time.time() - t_train) / step
                total[0] = max(100, min(n_steps, int(step + (budget_s - el) / sps)))
                log(f"[lora-dp] {sps:.2f} s/step -> schedule over {total[0]} of {n_steps} steps ({epochs} epochs)")
            last = b0 + step_rows >= len(enc_tr)
            if step % eval_every == 0 or last or el > budget_s:
                s = predict(enc_se); auc = roc_auc_score(ysel, s); hist.append((step, round(auc, 4), round(el / 60, 1)))
                log(f"[lora-dp] ep {ep} step {step}/{n_steps} loss {np.mean(losses):.4f} sel AUC {auc:.4f} "
                    f"{el/60:.1f} min {(time.time()-t_train)/step:.2f} s/step scale {scale[0]:.0f}")
                if auc > best[0]:
                    best = (auc, {k: v.detach().cpu().clone() for k, v in m0.state_dict().items()
                                  if "lora_" in k or k.startswith(("head", "norm"))}, step)
                if el > budget_s:
                    log("[lora-dp] wall-clock budget reached -> stopping"); stop = True
                if abort_below is not None and len(hist) == 1 and auc < abort_below:   # stuck start: see train_lora
                    log(f"[lora-dp] stuck start: sel AUC {auc:.4f} < {abort_below} -> abort"); stop = aborted = True
            if stop:
                break
        if stop:
            break
    for m in reps:
        m.load_state_dict(best[1], strict=False)
    log(f"[lora-dp] best sel AUC {best[0]:.4f} at step {best[2]}")

    def score(texts):
        if score_chunks <= 1:
            return predict(tok([str(t) for t in texts], truncation=True, max_length=max_len)["input_ids"])
        full = tok([str(t) for t in texts], truncation=True, max_length=max_len * score_chunks)["input_ids"]
        pieces, owner = [], []
        for i, e in enumerate(full):
            for c in range(0, max(1, len(e)), max_len):
                if c == 0 or len(e) - c >= 32:
                    pieces.append(e[c:c + max_len]); owner.append(i)
        z = predict(pieces); owner = np.asarray(owner)
        return np.bincount(owner, weights=z, minlength=len(full)) / np.maximum(1, np.bincount(owner, minlength=len(full)))
    @torch.no_grad()
    def embed(texts):
        for m in reps:
            m.eval()
        enc = tok([str(t) for t in texts], truncation=True, max_length=max_len)["input_ids"]
        idx = sorted(range(len(enc)), key=lambda i: len(enc[i])); shards = [idx[r::n] for r in range(n)]
        res = [None] * n

        def work(r):
            parts = []
            with torch.no_grad():                      # thread-local grad mode (see predict)
                for j, ids, am in _batches(enc, shards[r], bs * 4, pad):
                    with torch.autocast("cuda", dtype=dtype):
                        parts.append((j, reps[r].embed(ids.to(devices[r]), am.to(devices[r])).float().cpu().numpy()))
            res[r] = parts
        th = [threading.Thread(target=work, args=(r,)) for r in range(n)]
        [t.start() for t in th]; [t.join() for t in th]
        D = res[0][0][1].shape[1]; out = np.zeros((len(enc), D), np.float16)
        for parts in res:
            for j, e in parts:
                out[j] = e
        return out
    return score, dict(best_auc=best[0], best_step=best[2], steps=step, n_steps=n_steps, hist=hist, aborted=aborted,
                       minutes=round((time.time() - t_start) / 60, 1), embed=embed, state=best[1])
