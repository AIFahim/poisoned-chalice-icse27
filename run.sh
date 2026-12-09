#!/usr/bin/env bash
# AlienX Stage-2 reproduction run. Offline, one GPU (A100 80GB), about 5 h.
#
#   MODEL_PATH=/path/to/held_out_model PC_MANIFEST=/path/to/test.csv bash run.sh [output_dir]
#
# MODEL_PATH   directory of the held-out target model (HF format: config.json, tokenizer, weights)
# PC_MANIFEST  csv with columns sample_id,content (the files to score)
# output_dir   default: $MIA_OUTPUT_DIR (set to /output in the starter container), else ./output
#
# Writes <output_dir>/submission.csv (sample_id,membership_score; higher = more likely a member),
# <output_dir>/run.log and per-component scores in <output_dir>/work/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${MODEL_PATH:?set MODEL_PATH to the target model directory}"
: "${PC_MANIFEST:?set PC_MANIFEST to the csv of files to score (sample_id,content)}"
OUT_DIR="${1:-${MIA_OUTPUT_DIR:-$HERE/output}}"
mkdir -p "$OUT_DIR/work"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$OUT_DIR/hf_home"     # writable cache folder (the image's default is read-only under Apptainer)

for f in "$HERE/data/train.csv" "$HERE/alienx_s2pkg/adapters/cl34.pt" "$MODEL_PATH/config.json" "$PC_MANIFEST"; do
    [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }
done

python "$HERE/src/s2x_stage2.py" \
    --target "$MODEL_PATH" --manifest "$PC_MANIFEST" \
    --train "$HERE/data/train.csv" --pkg "$HERE/alienx_s2pkg" \
    --helpers "${PC_HELPERS:-all}" \
    --out "$OUT_DIR/submission.csv" --work "$OUT_DIR/work" 2>&1 | tee "$OUT_DIR/run.log"
