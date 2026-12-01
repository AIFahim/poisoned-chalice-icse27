# Full test of the Stage-2 package in the organisers' container

This runs `final_package/run.sh` exactly as the organisers will: inside the official starter image, on one GPU with
the memory of an A100 80 GB, offline, in a fresh process. A stand-in target model plays the held-out model, and
`validation.csv` with the labels removed plays the test file (same columns as the real one). Afterwards the
submission is scored on the 2,500 revealed validation labels.

Files here: `run_final_test.sh` (the Slurm job), `cap/sitecustomize.py` (test-only GPU memory limit, see step 4).
Neither is part of the package.

## What it does, step by step

1. **Container.** The official image `ghcr.io/poisoned-chalice/poisoned-chalice-starter:icse-2027` (Python 3.12,
   torch 2.13, transformers 5.15.1, pandas 3.0.5, no `accelerate`), converted to an Apptainer image because Sonic has
   no Docker. Apptainer runs Docker images unchanged.
2. **Package.** `final_package/` as shipped: code, `run.sh`, `data/`, `SHA256SUMS`, and the 121 GB
   `alienx_s2pkg/` (mounted from where it already lives on Sonic). Step 1 of the job re-checks every data file
   against `SHA256SUMS`, so the test provably runs the shipped bytes.
3. **Inputs.** Target model: a local copy of a public model (default `bigcode/starcoder2-3b`, the Stage-1 target, a
   decoder-only model of the size the organisers announced). Test file: `validation.csv` with the `membership`
   column emptied (5,000 files).
4. **GPU memory = A100 80 GB.** Sonic has no A100 80 GB, so the job uses an H100 (94 GB) and limits PyTorch to 79 GiB,
   the usable memory of an A100 80 GB, with `cap/sitecustomize.py` (Python loads it at start-up through
   `PYTHONPATH`). Any stage that would not fit on the organisers' card fails the same way here. An H100 is faster
   than an A100, so times here are optimistic; target training was measured on a real A100 earlier (4.4 h for 7B).
5. **Run.** `run.sh` with `MODEL_PATH` and `PC_MANIFEST` set, output to the job's folder.
6. **Check.** Format of `submission.csv` (columns, rows, order, no NaN) and AUC / TPR@1% / novelty / S on the
   2,500 revealed rows.

## Run it yourself on Sonic

Needs the UCD VPN and the Sonic account. Everything below is already in place under `/scratch/25275311/`.

```bash
ssh sonic
cd /scratch/25275311/alienx_final_test

# one-off: the official image as an Apptainer file (about 10 min; already done as containers/pc_starter.sif)
#   cd /scratch/25275311/containers && sbatch pull.sh

# start the test (default target: StarCoder2-3b, on sonicgpu22, capped at 79 GiB)
sbatch run_final_test.sh

# another stand-in target, e.g. Mellum-4b (last edition's held-out model):
sbatch --export=ALL,MODEL_REPO=/scratch/25275311/hf/hub/models--JetBrains--Mellum-4b-base run_final_test.sh

# watch it
squeue -u $USER
tail -f job_<jobid>.log                     # the job's progress
tail -f out_<jobid>/run.log                 # the package's own log
```

Results land in `out_<jobid>/`: `submission.csv` (the file the organisers would receive), `run.log`, `work/`
(each component's raw scores) and `test_manifest.csv` (the test file used). The end of `job_<jobid>.log` shows
`CHECKSUMS_OK`, `RUN_EXIT=0`, the format check and the score.

To use the H100 PCIe 80 GB on `sonicgpu8` instead (no cap needed, same memory as the A100 80 GB), change the
`--nodelist` line to `sonicgpu8` and remove `,PYTHONPATH=/cap,GPU_MEM_CAP_GIB=79` from the `--env` line.

## Run it anywhere with Docker (closest to the organisers)

On any Linux machine with an A100 80 GB (or larger), Docker and the NVIDIA container toolkit:

```bash
docker pull ghcr.io/poisoned-chalice/poisoned-chalice-starter:icse-2027
python3 -c "import pandas as pd; v=pd.read_csv('final_package/data/validation.csv'); v['membership']=None; v.to_csv('test.csv', index=False)"
docker run --rm --gpus all \
  -v $PWD/final_package:/pkg:ro -v /path/to/target_model:/model:ro -v $PWD/test.csv:/data/test.csv:ro \
  -v $PWD/output:/output -e MODEL_PATH=/model -e PC_MANIFEST=/data/test.csv \
  ghcr.io/poisoned-chalice/poisoned-chalice-starter:icse-2027 bash /pkg/run.sh /output
```

This is the command in `final_package/README.md`; `output/submission.csv` is the result.
