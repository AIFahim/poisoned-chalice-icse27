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


def _say(msg):
    print(f"[load] {msg}", flush=True)


def _short(e):
    return f"{type(e).__name__}: {str(e).strip().splitlines()[0][:160] if str(e).strip() else ''}"


# Optional libraries that tokenizers / custom model code often need but the starter container lacks. The package
# ships their wheels in wheels/; they are unpacked only when a load fails, so models that load normally (the five
# helpers, standard targets) run with exactly the container's own libraries.
EXTRA_WHEELS = {"sentencepiece": "sentencepiece", "google.protobuf": "protobuf", "tiktoken": "tiktoken",
                "einops": "einops", "accelerate": "accelerate"}
TOKENIZER_EXTRAS = ("sentencepiece", "google.protobuf", "tiktoken")
_enabled = set()


def enable_extras(modules):
    """Make the shipped wheels for `modules` importable (unpack into a writable folder, append to sys.path) and
    refresh transformers' cached "is X available" checks. Returns the modules newly enabled."""
    import importlib, importlib.util, glob, sys, tempfile, zipfile
    try:                                               # the package folder (a notebook has no __file__)
        home = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    except NameError:
        home = os.environ.get("PC_HOME", os.getcwd())
    wheel_dir = os.environ.get("PC_WHEELS") or os.path.join(home, "wheels")
    target = os.environ.get("PC_EXTRAS_DIR") or os.path.join(tempfile.gettempdir(), "alienx_extras")
    new = []
    for mod in modules:
        if mod in _enabled or mod not in EXTRA_WHEELS:
            continue
        _enabled.add(mod)
        try:
            if importlib.util.find_spec(mod) is not None:
                continue                                   # the environment already has it
        except (ImportError, ValueError):
            pass
        whl = sorted(glob.glob(os.path.join(wheel_dir, EXTRA_WHEELS[mod].replace("-", "_") + "-*.whl")))
        if not whl:
            _say(f"no shipped wheel for {mod}")
            continue
        os.makedirs(target, exist_ok=True)
        zipfile.ZipFile(whl[-1]).extractall(target)
        if target not in sys.path:
            sys.path.append(target)                        # appended: never shadows the container's own packages
        new.append(mod)
    if new:
        importlib.invalidate_caches()
        try:
            import transformers.utils.import_utils as iu   # its availability checks are lru_cached at first use
            for f in vars(iu).values():
                if callable(f) and hasattr(f, "cache_clear"):
                    f.cache_clear()
        except Exception:
            pass
        _say(f"enabled shipped libraries: {', '.join(new)} (from {wheel_dir})")
    return new


def _missing_modules(e):
    """Shipped extras that an error message asks for."""
    msg = str(e).lower()
    want = [m for m, d in EXTRA_WHEELS.items() if d in msg or m.split(".")[-1] in msg]
    if "protobuf" in msg or "sentencepiece" in msg or "tiktoken" in msg or "slow tokenizer" in msg or "backend tokenizer" in msg:
        want += list(TOKENIZER_EXTRAS)
    return list(dict.fromkeys(want))


def _tok_ok(tok):
    """A usable tokenizer turns code into a non-empty list of ints."""
    ids = encode_texts(tok, ["def add(a, b):\n    return a + b  # x"], 64)[0]
    return len(ids) > 0 and all(isinstance(i, int) for i in ids)


def _explicit_tokenizers(path):
    """Last-resort constructions from the files in the model folder, independent of tokenizer_config.json."""
    from transformers import PreTrainedTokenizerFast
    import json
    cfg = {}
    for f in ("tokenizer_config.json", "special_tokens_map.json"):
        try:
            for k, v in json.load(open(os.path.join(path, f))).items():
                if k.endswith("_token") and k not in cfg:
                    cfg[k] = v["content"] if isinstance(v, dict) else v
        except Exception:
            pass
    sp = {k: v for k, v in cfg.items() if isinstance(v, str)}
    tj = os.path.join(path, "tokenizer.json")
    if os.path.exists(tj):
        yield "PreTrainedTokenizerFast(tokenizer.json)", lambda: PreTrainedTokenizerFast(tokenizer_file=tj, **sp)
    if os.path.exists(os.path.join(path, "vocab.json")) and os.path.exists(os.path.join(path, "merges.txt")):
        from transformers import GPT2TokenizerFast
        yield "GPT2TokenizerFast(vocab.json, merges.txt)", lambda: GPT2TokenizerFast(
            os.path.join(path, "vocab.json"), os.path.join(path, "merges.txt"), **sp)
    for spf in ("tokenizer.model", "spiece.model", "sentencepiece.model", "sentencepiece.bpe.model"):
        if os.path.exists(os.path.join(path, spf)):
            enable_extras(TOKENIZER_EXTRAS)
            from transformers import LlamaTokenizer
            yield f"LlamaTokenizer({spf})", lambda spf=spf: LlamaTokenizer(os.path.join(path, spf), **sp)


def _patch_old_pad(tok, err):
    """Custom tokenizers written for transformers 4 define _pad() without the padding_side argument that newer
    versions pass. Make the class accept (and ignore) it. Returns True if a patch was applied."""
    if "padding_side" not in str(err) or "_pad" not in str(err):
        return False
    cls = type(tok); orig = cls._pad
    if getattr(orig, "_alienx_compat", False):
        return False
    def _pad(self, *a, padding_side=None, **k):
        return orig(self, *a, **k)
    _pad._alienx_compat = True
    cls._pad = _pad
    _say(f"{cls.__name__}._pad() predates the padding_side argument: accepted and ignored")
    return True


def load_tok(path):
    """Tokenizer from the model folder, for any Hugging Face-format checkpoint. Tries, in order: AutoTokenizer;
    AutoTokenizer with trust_remote_code; the same again with the shipped tokenizer libraries (sentencepiece,
    protobuf, tiktoken) and any library an error names; the slow class; then explicit constructions from
    tokenizer.json, vocab.json + merges.txt, or a SentencePiece model. A tokenizer is accepted only if it turns a
    code sample into token ids."""
    from transformers import AutoTokenizer
    # trust_remote_code=False first: same result as the default for standard models, and no interactive
    # "run custom code? [y/N]" prompt (which waits for input) for custom-code models
    attempts = [("AutoTokenizer", {"trust_remote_code": False}), ("AutoTokenizer(trust_remote_code)", {"trust_remote_code": True})]
    errors, tok, extras_tried = [], None, False
    i = 0
    while tok is None and i < len(attempts):
        label, kw = attempts[i]; i += 1
        try:
            t = AutoTokenizer.from_pretrained(path, **kw)
            try:
                ok = _tok_ok(t)
            except TypeError as e:
                if not _patch_old_pad(t, e):
                    raise
                ok = _tok_ok(t)
            if ok:
                tok = t; break
            errors.append(f"{label}: produced no token ids")
        except Exception as e:
            errors.append(f"{label}: {_short(e)}")
            new = enable_extras(_missing_modules(e) + ([] if extras_tried else list(TOKENIZER_EXTRAS)))
            extras_tried = True
            if new:                                       # retry both loaders with the libraries now available
                attempts += [(f"{l} + {','.join(new)}", k) for l, k in attempts[:2]]
        if i == len(attempts) and tok is None and not any(k.get("use_fast") is False for _, k in attempts):
            attempts += [("AutoTokenizer(use_fast=False, trust_remote_code)", {"use_fast": False, "trust_remote_code": True})]
    if tok is None:
        for label, make in _explicit_tokenizers(path):
            try:
                t = make()
                if _tok_ok(t):
                    tok = t; break
                errors.append(f"{label}: produced no token ids")
            except Exception as e:
                errors.append(f"{label}: {_short(e)}")
    for line in errors:
        _say(f"tokenizer attempt failed - {line}")
    if tok is None:
        raise RuntimeError(f"could not load a tokenizer from {path}: " + " | ".join(errors))
    if errors:
        _say(f"tokenizer loaded after {len(errors)} failed attempt(s): {type(tok).__name__}")
    if getattr(tok, "pad_token", None) is None:
        for cand in ("eos_token", "unk_token", "bos_token"):
            if getattr(tok, cand, None) is not None:
                try:
                    tok.pad_token = getattr(tok, cand); break
                except Exception:
                    pass
        else:
            try:
                tok.pad_token = tok.convert_ids_to_tokens(0)
            except Exception:
                pass
    try:
        tok.padding_side = "right"
    except Exception:
        pass
    return tok


def pad_id(tok):
    p = getattr(tok, "pad_token_id", None)
    if p is None:
        p = getattr(tok, "eos_token_id", None)
    return p if isinstance(p, int) else 0


def encode_texts(tok, texts, max_len):
    """Token ids (lists of ints, at most max_len) for each text. Uses the batch call when the tokenizer supports
    it and falls back to encoding one text at a time (some custom tokenizer classes support only that)."""
    texts = [str(t) for t in texts]
    try:
        ids = tok(texts, truncation=True, max_length=max_len)["input_ids"]
        if len(ids) == len(texts) and all(isinstance(x, (list, tuple)) for x in ids):
            return [[int(v) for v in x][:max_len] for x in ids]
    except Exception:
        pass
    out = []
    for t in texts:
        try:
            x = tok.encode(t)
        except Exception:
            x = tok(t)["input_ids"]
        if hasattr(x, "ids"):                              # a raw `tokenizers` Encoding
            x = x.ids
        if hasattr(x, "tolist"):
            x = x.tolist()
        if x and isinstance(x[0], (list, tuple)):
            x = x[0]
        out.append([int(v) for v in x][:max_len])
    return out


def _load_problems(info):
    """Weights the chosen class needs but could not take from the checkpoint (missing or of the wrong shape). Any
    such weight would be left at a random value, i.e. the class does not match the checkpoint."""
    if not isinstance(info, dict):
        return []
    bad = [str(k) for k in (info.get("missing_keys") or [])]
    bad += [str(k[0] if isinstance(k, (tuple, list)) else k) for k in (info.get("mismatched_keys") or [])]
    return bad


# generation settings that transformers 5 moved off the model config; code written for transformers 4 reads them
LEGACY_CONFIG_DEFAULTS = dict(max_length=20, min_length=0, do_sample=False, early_stopping=False, num_beams=1,
                              num_beam_groups=1, diversity_penalty=0.0, temperature=1.0, top_k=50, top_p=1.0,
                              typical_p=1.0, repetition_penalty=1.0, length_penalty=1.0, no_repeat_ngram_size=0,
                              encoder_no_repeat_ngram_size=0, bad_words_ids=None, num_return_sequences=1,
                              output_scores=False, return_dict_in_generate=False, forced_bos_token_id=None,
                              forced_eos_token_id=None, remove_invalid_values=False,
                              exponential_decay_length_penalty=None, suppress_tokens=None,
                              begin_suppress_tokens=None, chunk_size_feed_forward=0)


def _stub_transformers_onnx(err):
    """transformers 5 removed transformers.onnx; custom configs written for transformers 4 often import OnnxConfig
    classes from it only to describe ONNX export, which is never used here. Register a stand-in module."""
    if "transformers.onnx" not in str(err):
        return False
    import sys, types
    if "transformers.onnx" in sys.modules:
        return False
    mod = types.ModuleType("transformers.onnx")
    class OnnxConfig:
        def __init__(self, *a, **k): pass
    class OnnxConfigWithPast(OnnxConfig): pass
    class OnnxSeq2SeqConfigWithPast(OnnxConfigWithPast): pass
    class PatchingSpec:
        def __init__(self, *a, **k): pass
    for c in (OnnxConfig, OnnxConfigWithPast, OnnxSeq2SeqConfigWithPast, PatchingSpec):
        setattr(mod, c.__name__, c)
    mod.export = mod.validate_model_outputs = lambda *a, **k: None
    sys.modules["transformers.onnx"] = mod
    import transformers
    transformers.onnx = mod
    _say("model code imports transformers.onnx (removed in transformers 5, used only for ONNX export): stand-in added")
    return True


def _bloom_expand_mask(mask, tgt_length):
    b, src = mask.shape; tgt = tgt_length if tgt_length is not None else src
    return (~(mask[:, None, None, :].to(torch.bool))).expand(b, 1, tgt, src)


def _bloom_causal_mask(input_ids_shape, device, past_key_values_length):
    b, t = input_ids_shape; p = past_key_values_length
    m = torch.empty((t, t + p), dtype=torch.bool, device=device); ids = torch.arange(t, device=device)
    m[:, p:] = ids[:, None] < ids[None, :]
    if p > 0:
        m[:, :p] = False
    return m[None, None].expand(b, 1, t, t + p)


def _expand_mask(mask, dtype, tgt_len=None):
    b, src = mask.shape; tgt = tgt_len if tgt_len is not None else src
    inv = 1.0 - mask[:, None, None, :].expand(b, 1, tgt, src).to(dtype)
    return inv.masked_fill(inv.to(torch.bool), torch.finfo(dtype).min)


def _causal_mask(input_ids_shape, dtype, device, past_key_values_length=0):
    b, t = input_ids_shape
    m = torch.full((t, t), torch.finfo(dtype).min, device=device); c = torch.arange(t, device=device)
    m.masked_fill_(c < (c + 1).view(t, 1), 0); m = m.to(dtype)
    if past_key_values_length > 0:
        m = torch.cat([torch.zeros(t, past_key_values_length, dtype=dtype, device=device), m], -1)
    return m[None, None].expand(b, 1, t, t + past_key_values_length)


def _stub_removed_helpers(err):
    """transformers 5 removed the private attention-mask helpers _expand_mask / _make_causal_mask from its model
    modules; custom code written for transformers 4 imports them. Put back equivalents of the old functions."""
    import re, importlib
    m = re.search(r"cannot import name '(_expand_mask|_make_causal_mask)' from '(transformers\.models\.[\w.]+)'", str(err))
    if not m:
        return False
    try:
        mod = importlib.import_module(m.group(2))
    except Exception:
        return False
    bloom = ".bloom." in m.group(2)
    added = []
    for name, f in (("_expand_mask", _bloom_expand_mask if bloom else _expand_mask),
                    ("_make_causal_mask", _bloom_causal_mask if bloom else _causal_mask)):
        if not hasattr(mod, name):
            setattr(mod, name, f); added.append(name)
    if added:
        _say(f"model code imports {', '.join(added)} from {m.group(2)} (removed in transformers 5): old versions put back")
    return bool(added)


def _legacy_config(path, extra, err):
    """If err is model code asking its config for a removed generation setting, a config with those settings
    restored (to pass as config=...); otherwise None."""
    import re
    m = re.search(r"'(\w+)' object has no attribute '(\w+)'", str(err))
    if not m or m.group(2) not in LEGACY_CONFIG_DEFAULTS:
        return None
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(path, **extra)
    added = [k for k, v in LEGACY_CONFIG_DEFAULTS.items() if not hasattr(cfg, k) and setattr(cfg, k, v) is None]
    _say(f"{m.group(1)} lacks generation settings that transformers 5 removed ({', '.join(added[:4])}...): restored defaults")
    return cfg


def _try_load(cls, path, kw, extra, errors):
    """One class with one trust_remote_code setting, retrying after enabling a shipped library that an error
    names. Returns (model, weights not loaded) or (None, None)."""
    label = cls.__name__ + ("(trust_remote_code)" if extra.get("trust_remote_code") else "")
    report = {"output_loading_info": True}; cfg = {}
    for _ in range(12):                                    # each retry may unlock one more missing piece
        try:
            out = cls.from_pretrained(path, **kw, **extra, **report, **cfg)
            m, info = out if (report and isinstance(out, tuple)) else (out, {})
            return m, _load_problems(info)
        except Exception as e:
            if report and "output_loading_info" in str(e):  # custom from_pretrained without the load report
                report = {}; continue
            if _stub_transformers_onnx(e) or _stub_removed_helpers(e):
                continue
            if not cfg:
                try:
                    c = _legacy_config(path, extra, e)
                except Exception:
                    c = None
                if c is not None:
                    cfg = {"config": c}; continue
            errors.append(f"{label}: {_short(e)}")
            if not enable_extras(_missing_modules(e)):
                break
    return None, None


def _load_best(path, kw, classes, ignore=None):
    """The first load in which every weight comes from the checkpoint: each class first without, then with
    trust_remote_code. A load that would leave weights at random values (for example a custom-code model whose
    config names a built-in architecture, such as SantaCoder's "gpt2", when its own code cannot run) is never
    used: that would not be the target model. `ignore`: a regex of weights the caller does not use."""
    import gc, re
    errors = []
    for cls in classes:
        for extra in ({"trust_remote_code": False}, {"trust_remote_code": True}):
            m, bad = _try_load(cls, path, kw, extra, errors)
            if m is None:
                continue
            bad = [k for k in bad if not (ignore and re.search(ignore, k))]
            if not bad:
                return m, errors
            label = cls.__name__ + ("(trust_remote_code)" if extra["trust_remote_code"] else "")
            errors.append(f"{label}: rejected, {len(bad)} weights would be random (not in the checkpoint or of "
                          f"another shape, e.g. {bad[0]}): this class does not match the checkpoint")
            del m; gc.collect()
    return None, errors


def load_causal(path, **kw):
    """Causal LM from the fixed path, for any Hugging Face-format checkpoint: AutoModelForCausalLM, then with
    trust_remote_code, enabling shipped libraries (einops, accelerate, ...) that custom model code asks for."""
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
    m, errors = _load_best(path, kw, [AutoModelForCausalLM])
    for line in errors:
        _say(f"model attempt - {line}")
    if m is None:
        raise RuntimeError(f"could not load a causal LM from {path}: " + " | ".join(errors))
    return m


def load_backbone(path, **kw):
    """Any model whose hidden states the classifier can read: a causal LM if one loads completely, otherwise an
    image-text model (multimodal checkpoints) or the bare AutoModel (some custom checkpoints register only that)."""
    import transformers
    from transformers import AutoModelForCausalLM, AutoModel
    _v = tuple(int(x) for x in transformers.__version__.split(".")[:2] if x.isdigit())
    if "dtype" in kw and _v < (4, 56):
        kw["torch_dtype"] = kw.pop("dtype")
    import importlib.util
    if kw.get("low_cpu_mem_usage") and _v < (5, 0) and importlib.util.find_spec("accelerate") is None:
        kw.pop("low_cpu_mem_usage")
    classes = [AutoModelForCausalLM]
    for name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
        c = getattr(transformers, name, None)
        if c is not None:
            classes.append(c); break
    classes.append(AutoModel)
    m, errors = _load_best(path, kw, classes, ignore=r"(^|\.)(lm_head|embed_out|output_layer)\.")  # head unused
    for line in errors:
        _say(f"model attempt - {line}")
    if m is None:
        raise RuntimeError(f"could not load {path} as a causal LM or AutoModel: " + " | ".join(errors))
    return m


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
