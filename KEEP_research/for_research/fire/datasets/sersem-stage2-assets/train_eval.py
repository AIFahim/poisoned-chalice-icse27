"""Poisoned Chalice 2027 — SERSEM 复现 / 评估脚本（服务器 GPU 运行，python3 -s）。

用 pyarrow 直接读 parquet（避开 datasets 的 aiohttp/yarl 冲突）。
计算三路信号并算 AUC-ROC：
  LOSS     : 平均 token NLL（成员更低）
  MKP      : Min-K% (k=20% vocab) 平均最低概率 token 的 NLL
  SIGC     : SERSEM 信号C — 正确 next-token logit 相对全词表 Z-score -> sigmoid -> 乘权重掩码
  SERSEM(B): 逐层 hidden 池化(mean+掩码) -> 逐层 MLP 探针 -> top-5 集成

用法:
  CUDA_VISIBLE_DEVICES=0 python3 -s src/train_eval.py \
      --max_train 1500 --max_val 800 --max_len 2048
特征会缓存到 ~/poisoned_chalice/feats/，重跑自动复用。
"""
from __future__ import annotations
import argparse, os, glob, math
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

from weight_mask import build_weight_mask

DATA_BASE = "/home/zhangchuang4/.cache/huggingface/hub/datasets--Poisoned-Chalice--ICSE-2027-public/snapshots/2ed5468723efa5457a3665782c6979ea4dbac7c2"
MODEL_BASE = "/home/zhangchuang4/.cache/huggingface/hub/models--bigcode--starcoder2-3b/snapshots"
LANGS = ["Python", "Java", "Go", "Ruby", "Rust"]
LANG_KEY = {l: l.lower() for l in LANGS}  # weight_mask 需要 python/java/go/ruby/rust
FEAT_DIR = os.path.expanduser("~/poisoned_chalice/feats")


def load_model(model_dir: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, output_hidden_states=True, torch_dtype=torch.float16,
        device_map={"": device},
    )
    model.eval()
    return model, tok


def load_split(lang: str, split: str, max_files: int):
    path = f"{DATA_BASE}/{lang}/{split}-00000-of-00001.parquet"
    tbl = pq.read_table(path)
    cols = tbl.column("content").to_pylist()
    mem = tbl.column("membership").to_pylist()
    codes, labels = [], []
    for c, m in zip(cols, mem):
        codes.append(c)
        labels.append(1 if str(m).strip().lower() == "member" else 0)
    if max_files and len(codes) > max_files:
        codes, labels = codes[:max_files], labels[:max_files]
    return codes, labels


@torch.no_grad()
def extract(model, tok, code: str, lang: str, max_len: int, device: str):
    # 单次 tokenization，同时拿 input_ids 与 offset_mapping（含特殊 token，如 BOS），
    # 保证权重掩码与 hidden_states 严格同序对齐。
    enc = tok(code, return_tensors="pt", truncation=True, max_length=max_len,
              return_offsets_mapping=True)
    input_ids = enc["input_ids"][0]
    S = input_ids.shape[0]
    offs = enc["offset_mapping"][0].tolist()            # [[s,e],...] 长度 = S

    # 字符级权重掩码，按 token 的字符偏移区间取均值，对齐到每个 token
    mask = build_weight_mask(code, LANG_KEY[lang])
    tw = torch.ones(S)
    for i, (s, e) in enumerate(offs):
        if s == e:
            tw[i] = 1.0                                  # 特殊 token / 无字符（如 BOS、pad）
        else:
            seg = mask.weights[s:e] if s < len(mask.weights) else []
            tw[i] = float(sum(seg)) / len(seg) if seg else 1.0

    input_ids_dev = input_ids.unsqueeze(0).to(device)        # 移到 GPU
    attn = torch.ones(1, S, dtype=torch.long, device=device)
    out = model(input_ids=input_ids_dev, attention_mask=attn,
                output_hidden_states=True)
    hs = out.hidden_states
    assert hs is not None, "hidden_states is None — output_hidden_states 未生效"
    logits = out.logits[0]                      # [S, V] 在 device 上
    assert logits.shape[0] == S, f"logits {logits.shape[0]} != input_ids {S}"
    tw_dev = tw.to(device)                       # 权重掩码移到 device 与 H 对齐

    # LOSS: 平均 token NLL（成员越低）
    shift_logits = logits[:-1]
    shift_labels = input_ids_dev[0, 1:]          # 已在 device 上
    loss = F.cross_entropy(shift_logits, shift_labels, reduction="none")  # [S-1]
    loss_mean = float(loss.mean())

    # Min-K% (k = 20% of vocab): 最低概率 token 的平均 NLL（成员越低）
    V = logits.shape[-1]
    k = max(1, int(0.2 * V))
    probs = torch.log_softmax(logits[:-1], dim=-1)            # [S-1, V]
    nll = -probs
    mk = float(nll.topk(k, dim=-1, largest=True).values.mean())

    # SIGC: 正确 next-token logit 相对全词表 Z-score -> sigmoid -> 乘目标 token 权重
    correct = logits[:-1].gather(1, shift_labels.unsqueeze(1)).squeeze(1)
    mu = logits[:-1].mean(dim=-1); sigma = logits[:-1].std(dim=-1) + 1e-8
    z = torch.sigmoid((correct - mu) / sigma)
    tw_t = tw_dev[1:]
    sigc = float((z * tw_t).sum() / (tw_t.sum() + 1e-8))

    # SERSEM 信号B: 逐层池化 (mean + 掩码) -> [L, 2H]
    feats = []
    for l in range(1, len(hs)):                  # 跳过 embedding (layer 0)
        H = hs[l][0].float()                     # [S, H] 在 device 上
        mean_pool = H.mean(0)
        w = tw_dev.unsqueeze(1)
        masked = (H * w).sum(0) / (w.sum() + 1e-8)
        feats.append(torch.cat([mean_pool, masked], 0))
    feats = torch.stack(feats).cpu()            # [L, 2H]

    return {"loss": loss_mean, "mk": mk, "sigc": sigc, "feats": feats}


def extract_split(model, tok, lang, split, max_files, max_len, device):
    os.makedirs(FEAT_DIR, exist_ok=True)
    cache = os.path.join(FEAT_DIR, f"{lang}_{split}.pt")
    if os.path.exists(cache):
        print(f"  [cache hit] {cache}")
        return torch.load(cache, map_location="cpu")
    codes, labels = load_split(lang, split, max_files)
    L = len(codes)
    losses, mks, sigcs, feats_all, ys = [], [], [], [], []
    for i, (c, y) in enumerate(zip(codes, labels)):
        try:
            r = extract(model, tok, c, lang, max_len, device)
        except Exception as e:
            print(f"    [skip] {lang}/{split}#{i}: {e}")
            continue
        losses.append(r["loss"]); mks.append(r["mk"]); sigcs.append(r["sigc"])
        feats_all.append(r["feats"]); ys.append(y)
        if (i + 1) % 200 == 0:
            print(f"    {lang}/{split} {i+1}/{L}")
    data = {
        "feats": torch.stack(feats_all),         # [N, L, 2H]
        "loss": torch.tensor(losses),
        "mk": torch.tensor(mks),
        "sigc": torch.tensor(sigcs),
        "label": torch.tensor(ys),
    }
    torch.save(data, cache)
    print(f"  [saved] {cache} N={len(ys)}")
    return data


def auc(scores, labels):
    # 避免 torch->numpy（本机 torch/numpy C-API 不匹配），改用 tolist()
    if hasattr(scores, "tolist"):
        scores = scores.detach().cpu().tolist()
    if hasattr(labels, "tolist"):
        labels = labels.detach().cpu().tolist()
    s = sum(labels)
    if s == 0 or s == len(labels):
        return float("nan")
    try:
        return float(roc_auc_score(labels, scores))
    except Exception:
        return float("nan")


class Probe(nn.Module):
    def __init__(self, in_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x)


def train_probes(train_data, device, epochs=25, hidden=256, linear=False):
    feats = train_data["feats"]            # [N, L, 2H]
    y = train_data["label"].float().to(device)
    L = feats.shape[1]
    in_dim = feats.shape[2]
    probes, val_aucs = [], []
    for l in range(L):
        X = feats[:, l, :].to(device)
        p = (nn.Linear(in_dim, 1) if linear else Probe(in_dim, hidden)).to(device)
        opt = torch.optim.AdamW(p.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(epochs):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(p(X), y.unsqueeze(1))
            loss.backward(); opt.step()
        with torch.no_grad():
            prob = torch.sigmoid(p(X)).squeeze(1).cpu().float().tolist()
        probes.append(p.cpu()); val_aucs.append(auc(prob, y.cpu().tolist()))
    return probes, val_aucs


@torch.no_grad()
def sersem_score(val_data, probes, val_aucs, top_k=5, device="cpu"):
    feats = val_data["feats"]             # [N, L, 2H]
    L = feats.shape[1]
    prob_layers = []
    for l in range(L):
        X = feats[:, l, :]
        prob_layers.append(torch.sigmoid(probes[l](X)).squeeze(1))   # [N]
    probs = torch.stack(prob_layers, dim=0)                          # [L, N]
    order = sorted(range(L), key=lambda i: val_aucs[i], reverse=True)
    topk = order[:top_k]
    return probs[topk].mean(dim=0)                                   # [N] torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_train", type=int, default=1500)
    ap.add_argument("--max_val", type=int, default=800)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--linear", action="store_true", help="linear probe (默认 2-layer MLP)")
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--model_dir", type=str, default=None,
                    help="覆盖默认模型目录（Stage 2 任意 decoder-only LM，R2 不假设形状）")
    ap.add_argument("--data_dir", type=str, default=None,
                    help="覆盖默认数据目录（须含 <Lang>/train|validation-00000-of-00001.parquet）")
    args = ap.parse_args()

    # Stage 2 可移植性：允许任意模型/数据路径；形状由模型动态推导（len(hs)、hidden dim），
    # 从不依赖 vocab 数 / 层数 / 隐藏维等硬编码假设（满足提交契约 R2）。
    global MODEL_BASE, DATA_BASE
    if args.model_dir:
        MODEL_BASE = args.model_dir
    if args.data_dir:
        DATA_BASE = args.data_dir

    model_dir = glob.glob(os.path.join(MODEL_BASE, "*"))[0]
    print(f"model: {model_dir}  linear={args.linear} top_k={args.top_k} epochs={args.epochs}")
    model, tok = load_model(model_dir, args.device)
    print("model loaded.")

    results = defaultdict(dict)
    all_val_scores, all_val_labels = [], []
    for lang in LANGS:
        print(f"[extract] {lang}")
        tr = extract_split(model, tok, lang, "train", args.max_train, args.max_len, args.device)
        va = extract_split(model, tok, lang, "validation", args.max_val, args.max_len, args.device)
        # 基线 AUC（成员越高越好）
        results[lang]["LOSS"] = auc(-tr["loss"], tr["label"])
        results[lang]["MKP"]  = auc(-tr["mk"],  tr["label"])
        results[lang]["SIGC"] = auc( tr["sigc"], tr["label"])
        # 每语言独立探针：避免语言身份泄露到 member/non-member 判定
        probes, tr_aucs = train_probes(tr, args.device, epochs=args.epochs, linear=args.linear)
        s = sersem_score(va, probes, tr_aucs, top_k=args.top_k, device=args.device)
        results[lang]["SERSEM"] = auc(s, va["label"].tolist())
        all_val_scores.append(s)
        all_val_labels.append(va["label"])
        print(f"  {lang}: SERSEM={results[lang]['SERSEM']:.4f}")

    Sall = torch.cat(all_val_scores)
    Yall = torch.cat(all_val_labels)
    results["Overall"]["SERSEM"] = auc(Sall, Yall.tolist())

    print("\n=== AUC-ROC (subset dev) ===")
    header = "Lang      " + "".join(f"{m:>10}" for m in ["LOSS", "MKP", "SIGC", "SERSEM"])
    print(header)
    for lang in LANGS + ["Overall"]:
        row = f"{lang:<10}"
        for m in ["LOSS", "MKP", "SIGC", "SERSEM"]:
            v = results.get(lang, {}).get(m)
            row += f"{v:>10.4f}" if isinstance(v, (int, float)) else f"{'--':>10}"
        print(row)
    print(f"\n(per-language {'linear' if args.linear else 'MLP'} probes; 各语言 top-{args.top_k} 层由该语言训练 AUC 选出)")


if __name__ == "__main__":
    main()
