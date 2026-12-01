#!/bin/bash
# Full test of the AlienX Stage-2 package, the way the organisers will run it: the official starter image
# (Apptainer), one H100 (80 or 94 GB) limited to 79 GiB (= usable memory of an A100 80 GB), offline, a fresh process, a stand-in target model and a 5,000-file test file in the
# evaluation format (validation.csv without labels). Afterwards the result is scored on the 2,500 revealed labels.
#SBATCH --job-name=alienx_final
#SBATCH --partition=csgpu
#SBATCH --constraint=h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=10:00:00
#SBATCH --output=/scratch/25275311/alienx_final_test/job_%j.log
set -uo pipefail
module load apptainer/1.3.4-gcc-11.5.0-ojp6nts
T=/scratch/25275311/alienx_final_test
PKG=/scratch/25275311/alienx_final_package                 # code, run.sh, data/, SHA256SUMS (as shipped)
S2PKG=/scratch/25275311/s2pkg                              # the 121 GB helper package (mounted as alienx_s2pkg/)
# the official image ghcr.io/poisoned-chalice/poisoned-chalice-starter:icse-2027, unpacked as a folder (Apptainer
# "sandbox") on this node's local disk: same software as the .sif form, without the squashfs step that fails on Sonic.
# Its layers are read from the cache, where they were placed after a checksum-verified download.
export APPTAINER_CACHEDIR=/scratch/25275311/containers/cache APPTAINER_TMPDIR=/tmp/${USER}_pctmp_${SLURM_JOB_ID}
SIF=/tmp/${USER}_pcsb_${SLURM_JOB_ID}; mkdir -p "$APPTAINER_TMPDIR"
trap 'rm -rf "$SIF" "$APPTAINER_TMPDIR"' EXIT
MODEL_REPO=${MODEL_REPO:-/scratch/25275311/hf/hub/models--bigcode--starcoder2-3b}
SNAP=$(ls -d "$MODEL_REPO"/snapshots/* | head -1); SNAP_REL=${SNAP#$MODEL_REPO/}
OUT=$T/out_${SLURM_JOB_ID}; mkdir -p "$OUT"
B="-B $T/cap:/cap:ro -B $PKG:/pkg:ro -B $S2PKG:/pkg/alienx_s2pkg:ro -B $MODEL_REPO:/modelrepo:ro -B $OUT:/output -B $T/scores_attacks_full.csv:/ref/scores_attacks_full.csv:ro"
echo "== $(date) 0. unpack the official image on local disk"
apptainer build --sandbox --force "$SIF" docker://ghcr.io/poisoned-chalice/poisoned-chalice-starter:icse-2027 > "$OUT/image_build.log" 2>&1 \
  && echo IMAGE_OK || { echo IMAGE_FAILED; tail -5 "$OUT/image_build.log"; exit 1; }
echo "== $(date) node $(hostname)  target $MODEL_REPO"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo "test cap: PyTorch limited to 79 GiB"
apptainer exec --cleanenv $SIF python -c "import sys,torch,transformers,pandas,numpy,sklearn,scipy;print('container: python',sys.version.split()[0],'torch',torch.__version__,'transformers',transformers.__version__,'pandas',pandas.__version__,'numpy',numpy.__version__)"

echo "== $(date) 1. checksums of every shipped data file"
apptainer exec --cleanenv $B $SIF bash -c "cd /pkg && sha256sum -c --quiet SHA256SUMS" && echo CHECKSUMS_OK || echo CHECKSUMS_FAILED

echo "== $(date) 2. test file in the evaluation format (validation.csv, labels removed)"
apptainer exec --cleanenv $B $SIF python -c "import pandas as pd; v=pd.read_csv('/pkg/data/validation.csv'); v['membership']=None; v.to_csv('/output/test_manifest.csv', index=False); print(len(v), 'files')"

echo "== $(date) 3. the package itself: run.sh"
S0=$(date +%s)
apptainer exec --nv --cleanenv $B \
  --env MODEL_PATH=/modelrepo/$SNAP_REL,PC_MANIFEST=/output/test_manifest.csv,HF_HOME=/output/hf_home,PYTHONPATH=/cap,GPU_MEM_CAP_GIB=79 \
  $SIF bash /pkg/run.sh /output
echo "RUN_EXIT=$?  wall $(( ($(date +%s)-S0)/60 )) min"

echo "== $(date) 4. score on the 2,500 revealed validation labels"
apptainer exec --cleanenv $B $SIF python - <<'PY'
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
v = pd.read_csv("/pkg/data/validation.csv"); s = pd.read_csv("/output/submission.csv")
ok = list(s.columns) == ["sample_id", "membership_score"] and len(s) == len(v) and (s.sample_id.values == v.sample_id.values).all()
print("submission.csv format:", "OK" if ok else "WRONG", "| rows", len(s), "| NaN", int(s.membership_score.isna().sum()))
L = v.membership.notna().values; y = (v.membership[L] == "member").values.astype(int); sc = s.membership_score.values[L]
R = pd.read_csv("/ref/scores_attacks_full.csv")[["neg_loss", "mink20", "mink20pp", "zlib"]].values[L]
k = sum((R[:, j] > np.quantile(R[y == 0, j], .99)).astype(int) for j in range(4))
auc = roc_auc_score(y, sc); thr = np.quantile(sc[y == 0], .99); hit = (sc > thr) & (y == 1)
nov = ((1 - k / 4) * hit).sum() / (y == 1).sum()
print(f"revealed rows: AUC {auc:.4f}  TPR@1% {hit.sum()/(y==1).sum():.3f}  novelty {nov:.4f}  S {(auc+nov)/2:.4f}")
PY
grep -E "STATS|FAILED|final components|peak GPU" "$OUT/run.log" | tail -12
echo "== $(date) done"
