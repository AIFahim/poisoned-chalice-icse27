#!/usr/bin/env bash
# Quick end-to-end check of the package (about 20-40 min on one A100): every stage of run.sh runs, but the target
# classifier trains on 2,000 rows for 60 updates only and 250 validation files are scored. Use it once in the
# starter container before the real run; its scores are meaningless, only "it runs and writes the file" matters.
#
#   MODEL_PATH=/path/to/any_small_causal_lm bash smoke_test.sh [output_dir]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${MODEL_PATH:?set MODEL_PATH to a target model directory (any decoder-only causal LM)}"
OUT_DIR="${1:-${MIA_OUTPUT_DIR:-$HERE/smoke_output}}"
mkdir -p "$OUT_DIR/work"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$OUT_DIR/hf_home"     # writable cache folder (the image's default is read-only under Apptainer)

# a small manifest in the evaluation format: validation.csv columns, labels removed, 50 files per language
python - "$HERE/data/validation.csv" "$OUT_DIR/smoke_manifest.csv" <<'PY'
import sys, pandas as pd
v = pd.read_csv(sys.argv[1]); v["membership"] = None
v.groupby(v.sample_id.str.split("-").str[0], group_keys=False).head(50).to_csv(sys.argv[2], index=False)
PY

RC=0
python "$HERE/src/s2x_stage2.py" \
    --target "$MODEL_PATH" --manifest "$OUT_DIR/smoke_manifest.csv" \
    --train "$HERE/data/train.csv" --pkg "$HERE/alienx_s2pkg" \
    --helpers "${PC_HELPERS:-all}" \
    --out "$OUT_DIR/submission.csv" --work "$OUT_DIR/work" \
    --smoke-train-rows 2000 --smoke-max-steps 60 2>&1 | tee "$OUT_DIR/smoke.log" || RC=$?

python - "$OUT_DIR/smoke_manifest.csv" "$OUT_DIR/submission.csv" "$OUT_DIR/smoke.log" "$RC" <<'PY'
import os, sys, pandas as pd
m, log, rc = pd.read_csv(sys.argv[1]), open(sys.argv[3]).read(), int(sys.argv[4])
result = [l for l in log.splitlines() if "RESULT:" in l]
if not os.path.exists(sys.argv[2]):
    print("\nSMOKE TEST: FAIL - no submission written, exit code", rc)
    print("  ", result[-1].split("RESULT:")[-1].strip() if result else "no RESULT line")
    sys.exit(1)
s = pd.read_csv(sys.argv[2])
ok = list(s.columns) == ["sample_id", "membership_score"] and len(s) == len(m) and s.membership_score.notna().all() \
     and (s.sample_id.values == m.sample_id.values).all()
failed = [l for l in log.splitlines() if "FAILED" in l]
print("\nSMOKE TEST:", "PASS" if ok and not failed and rc == 0 else "FAIL")
print("  rows", len(s), "of", len(m), "| columns", list(s.columns), "| exit code", rc)
print("  stage failures:", failed or "none")
print("  ", result[-1].split("RESULT:")[-1].strip() if result else "no RESULT line")
sys.exit(0 if ok and not failed and rc == 0 else 1)
PY
