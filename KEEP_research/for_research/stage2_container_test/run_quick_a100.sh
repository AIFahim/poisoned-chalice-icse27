#!/bin/bash
# Early, cut-down check of the AlienX package in the official starter image on Sonic's A100 40 GB (the full test
# needs an 80 GB card and waits for an H100). Every stage of the package runs - checksums, target training (short:
# 2,000 rows, 60 updates), target scoring, helper scoring, fusion, output - but only the two helpers that fit in 40 GB
# (qw14, ds67), on 250 validation files. It answers "does the shipped code run in the organisers' container", not
# "does it fit in 80 GB" (that is the full test, run_final_test.sh).
#SBATCH --job-name=alienx_quick
#SBATCH --partition=csgpu
#SBATCH --constraint=a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/25275311/alienx_final_test/quick_%j.log
set -uo pipefail
module load apptainer/1.3.4-gcc-11.5.0-ojp6nts
T=/scratch/25275311/alienx_final_test
PKG=/scratch/25275311/alienx_final_package
S2PKG=/scratch/25275311/s2pkg
MODEL_REPO=${MODEL_REPO:-/scratch/25275311/hf/hub/models--bigcode--starcoder2-3b}
SNAP=$(ls -d "$MODEL_REPO"/snapshots/* | head -1); SNAP_REL=${SNAP#$MODEL_REPO/}
export APPTAINER_CACHEDIR=/scratch/25275311/containers/cache APPTAINER_TMPDIR=/tmp/${USER}_pctmp_${SLURM_JOB_ID}
SIF=/tmp/${USER}_pcsb_${SLURM_JOB_ID}; mkdir -p "$APPTAINER_TMPDIR"
trap 'rm -rf "$SIF" "$APPTAINER_TMPDIR"' EXIT
OUT=$T/quick_out_${SLURM_JOB_ID}; mkdir -p "$OUT/work"
B="-B $PKG:/pkg:ro -B $S2PKG:/pkg/alienx_s2pkg:ro -B $MODEL_REPO:/modelrepo:ro -B $OUT:/output"

echo "== $(date) 0. unpack the official image on local disk"
apptainer build --sandbox --force "$SIF" docker://ghcr.io/poisoned-chalice/poisoned-chalice-starter:icse-2027 > "$OUT/image_build.log" 2>&1 \
  && echo IMAGE_OK || { echo IMAGE_FAILED; tail -5 "$OUT/image_build.log"; exit 1; }
echo "== $(date) node $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
apptainer exec --cleanenv $SIF python -c "import sys,torch,transformers,pandas,numpy;print('container: python',sys.version.split()[0],'torch',torch.__version__,'transformers',transformers.__version__,'pandas',pandas.__version__,'numpy',numpy.__version__)"

echo "== $(date) 1. test file: 50 validation files per language, labels removed"
apptainer exec --cleanenv $B $SIF python -c "
import pandas as pd; v = pd.read_csv('/pkg/data/validation.csv'); v['membership'] = None
v.groupby(v.sample_id.str.split('-').str[0], group_keys=False).head(50).to_csv('/output/quick_manifest.csv', index=False)"

echo "== $(date) 2. the package code (same entry run.sh calls), short target training, helpers qw14 + ds67"
apptainer exec --nv --cleanenv $B --env HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,TOKENIZERS_PARALLELISM=false,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,HF_HOME=/output/hf_home \
  $SIF python /pkg/src/s2x_stage2.py --target /modelrepo/$SNAP_REL --manifest /output/quick_manifest.csv \
  --train /pkg/data/train.csv --pkg /pkg/alienx_s2pkg --out /output/submission.csv --work /output/work \
  --helpers qw14,ds67 --smoke-train-rows 2000 --smoke-max-steps 60 2>&1 | tee "$OUT/run.log"
echo "RUN_EXIT=${PIPESTATUS[0]}"

echo "== $(date) 3. output check"
apptainer exec --cleanenv $B $SIF python -c "
import pandas as pd; m = pd.read_csv('/output/quick_manifest.csv'); s = pd.read_csv('/output/submission.csv')
ok = list(s.columns) == ['sample_id', 'membership_score'] and len(s) == len(m) and s.membership_score.notna().all() and (s.sample_id.values == m.sample_id.values).all()
print('QUICK CHECK:', 'PASS' if ok else 'FAIL', '| rows', len(s), 'of', len(m))"
grep -E "FAILED|final components|STATS|truncated decoder|best sel AUC" "$OUT/run.log" | tail -8
echo "== $(date) done"
