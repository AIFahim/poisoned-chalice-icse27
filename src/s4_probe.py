"""Target-only hidden-state probe: bagged MLP on the target's own pooled hidden states (+ its attack scalars).

Features come from src/s2_extract.py run on the TARGET (pools: head = mean of the first 512 tokens, mean, mink =
mean over the 20% lowest-probability tokens; 4 relative depths each). Trained on train.csv minus the md5%33
selection rows (early stopping), optionally + the revealed validation rows of the other md5 half (--val-fold).
Saves <out>/<name>_val.npy (5,000 validation rows) and prints honest metrics on the scored rows.
Usage: python src/s4_probe.py --prefix /scratch/.../starcoder2-7b --name p_sc7b [--pools head,mink] [--val-fold 0]
"""
import os, json, hashlib, argparse, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve

ap = argparse.ArgumentParser()
ap.add_argument("--prefix", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--pools", default="head,mink"); ap.add_argument("--scalars", type=int, default=1)
ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--hidden", type=int, default=1024)
ap.add_argument("--val-fold", type=int, default=-1)
ap.add_argument("--out", default="/scratch/25275311/s2r/x")
ap.add_argument("--attacks", default="/home/people/25275311/mia/scores_attacks_full.csv")
a = ap.parse_args()
dev = "cuda"
P = a.pools.split(",")


def load(split):
    m = pd.read_csv(f"{a.prefix}_{split}_meta.csv")
    X = np.concatenate([np.load(f"{a.prefix}_{split}_{p}.npy").astype(np.float32) for p in P], 1)
    if a.scalars:
        X = np.concatenate([X, np.load(f"{a.prefix}_{split}_scalars.npy").astype(np.float32)], 1)
    return m, X


mt, Xt = load("train"); mv, Xv = load("validation")
yt = (mt.membership == "member").values.astype(np.float32)
sel = np.array([int(hashlib.md5(str(x).encode()).hexdigest(), 16) % 33 == 0 for x in mt.sample_id])
vfold = np.array([int(hashlib.md5(str(x).encode()).hexdigest(), 16) % 2 for x in mv.sample_id])
lab = mv.membership.notna().values
Xtr, ytr = Xt[~sel], yt[~sel]
if a.val_fold >= 0:
    m = lab & (vfold != a.val_fold)
    Xtr = np.concatenate([Xtr, Xv[m]]); ytr = np.r_[ytr, (mv.membership[m] == "member").values.astype(np.float32)]
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
Z = lambda X: torch.tensor(np.nan_to_num((X - mu) / sd), dtype=torch.float32, device=dev)
Ttr, Tsel, Tv = Z(Xtr), Z(Xt[sel]), Z(Xv); Ytr = torch.tensor(ytr, device=dev)


def fit(seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Dropout(0.1), nn.Linear(Ttr.shape[1], a.hidden), nn.GELU(), nn.Dropout(0.3), nn.Linear(a.hidden, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4); best, bad, state = -1, 0, None
    for ep in range(60):
        net.train(); perm = torch.randperm(len(Ttr), device=dev)
        for i in range(0, len(perm), 512):
            j = perm[i:i + 512]; loss = nn.functional.binary_cross_entropy_with_logits(net(Ttr[j]).squeeze(1), Ytr[j])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            auc = roc_auc_score(yt[sel], net(Tsel).squeeze(1).cpu().numpy())
        if auc > best:
            best, bad, state = auc, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        return net(Tv).squeeze(1).cpu().numpy(), best


outs = [fit(s) for s in range(a.seeds)]
s = np.mean([o[0] for o in outs], 0); os.makedirs(a.out, exist_ok=True); np.save(f"{a.out}/{a.name}_val.npy", s)
L = lab & ((vfold == a.val_fold) if a.val_fold >= 0 else True); y = (mv.membership[L] == "member").values.astype(int); sL = s[L]
R = pd.read_csv(a.attacks)[["neg_loss", "mink20", "mink20pp", "zlib"]].values[L]
k = sum((R[:, j] > np.quantile(R[y == 0, j], 0.99)) for j in range(4))
thr = np.quantile(sL[y == 0], 0.99); hit = (sL > thr) & (y == 1); nov = float(((1 - k / 4) * hit).sum() / y.sum())
auc = roc_auc_score(y, sL); fp, tp, _ = roc_curve(y, sL)
print("RESULT", json.dumps(dict(name=a.name, auc=round(auc, 4), tpr1=round(float(tp[fp <= .01].max()), 4),
                                S=round((auc + nov) / 2, 4), sel_auc=[round(o[1], 4) for o in outs], dims=int(Ttr.shape[1]))), flush=True)
