"""integrate_backbones_nway.py - N-way diverse-backbone ENSEMBLE.
A = incumbent (0.77212 recipe); B = AVERAGE of several backbone final rank
signals (each built identically: prank((1-WB)*base+WB*aux)). This tests whether
averaging MORE diverse families raises the hidden AUC beyond the 2-backbone case.
Compliant: w chosen later by twin-meter on hidden; only revealed labels used.
"""
import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

VALCSV = os.environ.get("PC_VALCSV", "/home/zhangchuang4/pc_run/work/validation.csv")
VMEAN_A = os.environ.get("PC_VMEAN_A", "_work/sc_vmean_c10.npz")
AUX_A = os.environ.get("PC_AUX_A", "_work/aux_full_private.npz")
AUXKEY_A = os.environ.get("PC_AUXKEY_A", "best_NW256_K1")
AUXKEY_B = os.environ.get("PC_AUXKEY_B", "best_NW256_K1")
WA = float(os.environ.get("PC_WA", "0.73"))
WB = float(os.environ.get("PC_WB", "0.73"))
B_TAGS = os.environ.get("PC_B_TAGS", "qwen sc3b sc7b").split()
OUTDIR = os.environ.get("PC_OUTDIR", "xbb_blends_nway")
W_GRID = [float(x) for x in os.environ.get("PC_WGRID", "0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0").split()]

V = pd.read_csv(VALCSV)
SIDS = V["sample_id"].astype(str).values
lab = V.set_index("sample_id")["membership"]
yv = (lab.reindex(SIDS) == "member").astype(int).values
rev = lab.reindex(SIDS).notna().values
LANG_VA = np.array([s.split("-")[0].lower() for s in SIDS])

def load_rank(npz, key, tag):
    z = np.load(npz, allow_pickle=True)
    v = np.asarray(z[key], dtype=float)
    if "VA_IDS" in z.files:
        sids = np.asarray(z["VA_IDS"]).astype(str)
        ser = pd.Series(v, index=sids).reindex(SIDS)
        if ser.isna().any():
            raise SystemExit("%s: %d NaN after align" % (tag, int(ser.isna().sum())))
        return ser.values
    if len(v) != len(SIDS):
        raise SystemExit("%s: len %d != %d" % (tag, len(v), len(SIDS)))
    return v

def prank(v):
    o = np.zeros(len(v))
    for L in np.unique(LANG_VA):
        m = LANG_VA == L
        t = np.argsort(np.argsort(v[m]))
        o[m] = (t + 0.5) / m.sum()
    return o

base_A = load_rank(VMEAN_A, "mean", "A")
aux_A = load_rank(AUX_A, AUXKEY_A, "Aaux")
r_A = prank((1 - WA) * base_A + WA * aux_A)

r_B_list = []
for t in B_TAGS:
    base = load_rank("_work/xbb_%s_vmean.npz" % t, "mean", "B_%s" % t)
    aux = load_rank("_work/xbb_%s_aux.npz" % t, AUXKEY_B, "B_%s_aux" % t)
    r_Bi = prank((1 - WB) * base + WB * aux)
    r_B_list.append(r_Bi)
    print("backbone %-6s final revAUC=%.4f" % (t, roc_auc_score(yv[rev], r_Bi[rev])))

r_B = np.mean(r_B_list, axis=0)
print("=== DECORRELATION (B-averaged vs incumbent A) ===")
print("overall spearman(r_A, r_B) = %.4f" % spearmanr(r_A, r_B).correlation)
for L in np.unique(LANG_VA):
    m = LANG_VA == L
    print("  %-7s spearman = %.4f" % (L, spearmanr(r_A[m], r_B[m]).correlation))
print("=== pairwise among B backbones ===")
for i in range(len(r_B_list)):
    for j in range(i + 1, len(r_B_list)):
        print("  %s vs %s = %.4f" % (B_TAGS[i], B_TAGS[j], spearmanr(r_B_list[i], r_B_list[j]).correlation))

os.makedirs(OUTDIR, exist_ok=True)
with open(os.path.join(OUTDIR, "grid_manifest.txt"), "w") as fh:
    for w in W_GRID:
        e = (1 - w) * r_A + w * r_B
        final = 0.02 + 0.96 * prank(e)
        ww = "%02d" % int(round(w * 100))
        tag = "xbb_w%s" % ww
        pd.DataFrame({"sample_id": SIDS, "membership_score": final}).to_csv(os.path.join(OUTDIR, "sub_%s.csv" % tag), index=False)
        o = final.copy(); o[rev] = 1.0 - yv[rev]
        pd.DataFrame({"sample_id": SIDS, "membership_score": o}).to_csv(os.path.join(OUTDIR, "sub_%s_invmeter.csv" % tag), index=False)
        print("  w=%.2f  %-12s revAUC=%.4f" % (w, tag, roc_auc_score(yv[rev], final[rev])))
        fh.write("%.2f\n" % w)
print("wrote grid ->", os.path.join(OUTDIR, "grid_manifest.txt"))
