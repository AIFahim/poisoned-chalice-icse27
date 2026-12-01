# AlienX - Poisoned Chalice ICSE 2027, Stage-2 reproduction package

Membership scores for code files against a held-out target model. The run trains a LoRA classifier on the
target model with the `train.csv` labels, scores the files with it and with five shipped reference
classifiers (public code models + LoRA adapters trained on `train.csv`), and averages the per-language
ranks of the six scores.

## Contents (121 GiB = 130 GB)

| path | what | size |
|---|---|---|
| `run.sh` | entry point: produces the scores | - |
| `stage2_submission.ipynb` | the same pipeline as one notebook (identical code, inlined) | 47 KB |
| `src/s2x_stage2.py`, `src/s2_lora.py`, `src/s2_extract.py` | the code `run.sh` executes | 47 KB |
| `src/s2_ref_pretrain.py`, `src/s2x_ref.py`, `src/s2x_trim.py` | the scripts that produced the shipped artifacts (not run in Stage 2); see `TRAINING.md` | 20 KB |
| `data/train.csv` | Stage-1 training labels (49,040 files): trains the target classifier during the run | 331 MB |
| `data/validation.csv` | Stage-1 validation files: used only by `smoke_test.sh` and the training scripts | 39 MB |
| `alienx_s2pkg/models/{cl34,qw32,qw14,ds33,ds67}/` | public base models cut to the decoder layers the adapters use (CodeLlama-34B, Qwen2.5-Coder-32B, Qwen2.5-Coder-14B, DeepSeek-Coder-33B, DeepSeek-Coder-6.7B) | 118 GB |
| `alienx_s2pkg/adapters/*.pt` | LoRA + classification-head weights, trained on `train.csv` only | 3.6 GB |
| `requirements.txt` | Python packages, for running without the official container | - |
| `MODEL_LICENSES.md`, `licenses/` | licences of the five redistributed base models (full texts) | 60 KB |
| `smoke_test.sh` | 20-40 min end-to-end check on 250 files | - |
| `TRAINING.md` | how every shipped artifact was trained, with the commands | - |
| `SHA256SUMS` | checksums of every data file | - |

## Requirements

**Hardware**

| | needed | measured in our test (3B target, 5,000 files) |
|---|---|---|
| GPU | one NVIDIA GPU with bf16 support (Ampere or newer, e.g. A100, H100) and at least 48 GB memory; recommended: A100 80 GB | peak 37 GiB (run with the GPU limited to 79 GiB) |
| system RAM | 32 GB or more | peak 19 GiB |
| disk | about 140 GB free for the package, plus the target model and a few MB of output | 121 GiB package |
| CPU | any; more cores only speed up tokenisation | 16 cores |
| time | about 4-5 h for a 3B target and 25,000 files on one A100 80 GB (about 6-7 h for a 7B target) | 85.7 min on an H100 for 5,000 files |

**Software**

- Linux (x86-64) with an NVIDIA driver that supports CUDA 12 (driver 525 or newer).
- Either the official container image (nothing to install) or Python 3.11+ with the packages in
  `requirements.txt` and a CUDA build of PyTorch (>= 2.2; tested 2.13.0).
- No internet connection: every model is loaded from local files. `accelerate`, `peft` and `bitsandbytes` are
  not needed.

## How to run

You need two inputs:

- **the target model**: a folder in Hugging Face format (`config.json`, tokenizer files, weights);
- **the test file**: a csv with the columns of `validation.csv` (`sample_id`, `content`; a `membership` column, if
  present, is ignored).

Step 0, once: after copying the package, check that it arrived intact (inside the package folder):

```bash
sha256sum -c SHA256SUMS          # every line must say OK
```

Then use **one** of the three options below. All of them run the same `run.sh` and write
`<output>/submission.csv`.

### Option A: Docker with the official image (closest to the organisers' setup)

```bash
mkdir -p /path/to/output && chmod 777 /path/to/output       # the image runs as user 1000; it must be able to write here
docker run --rm --gpus all \
  -v /path/to/alienx_package:/pkg:ro \
  -v /path/to/target_model:/model:ro \
  -v /path/to/test.csv:/data/test.csv:ro \
  -v /path/to/output:/output \
  -e MODEL_PATH=/model -e PC_MANIFEST=/data/test.csv \
  ghcr.io/poisoned-chalice/poisoned-chalice-starter:icse-2027 bash /pkg/run.sh /output
```

### Option B: Apptainer / Singularity (HPC clusters without Docker, e.g. Slurm)

```bash
apptainer build --sandbox pc_starter docker://ghcr.io/poisoned-chalice/poisoned-chalice-starter:icse-2027   # once
apptainer exec --nv --cleanenv \
  -B /path/to/alienx_package:/pkg:ro -B /path/to/target_model:/model:ro \
  -B /path/to/test.csv:/data/test.csv:ro -B /path/to/output:/output \
  --env MODEL_PATH=/model,PC_MANIFEST=/data/test.csv \
  pc_starter bash /pkg/run.sh /output
```

A `.sif` file instead of `--sandbox` works too.

### Option C: plain Python (no container)

```bash
python3 -m venv venv && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126      # a CUDA build matching your driver
pip install -r /path/to/alienx_package/requirements.txt
MODEL_PATH=/path/to/target_model PC_MANIFEST=/path/to/test.csv bash /path/to/alienx_package/run.sh /path/to/output
```

### Notebook form (optional)

`stage2_submission.ipynb` contains the same code. Set `MODEL_PATH` and `PC_MANIFEST` (environment variables or
the first code cell) and run it from inside the package folder, e.g.
`jupyter nbconvert --to notebook --execute stage2_submission.ipynb --ExecutePreprocessor.timeout=-1`.

### Output

- `<output>/submission.csv`: columns `sample_id,membership_score`, one row per input file in the input order;
  higher = more likely a member;
- `<output>/run.log`: the full log (time, peak GPU and peak RAM per stage);
- `<output>/work/`: each component's raw scores.

### Quick check (optional)

`smoke_test.sh` runs every stage on 250 validation files with a 60-update target training (20-40 min) and
prints `SMOKE TEST: PASS` or `FAIL`. Same options as above, with `smoke_test.sh` in place of `run.sh` and no
test file needed, e.g. `MODEL_PATH=/path/to/target_model bash smoke_test.sh /path/to/output`.

## What the run does

| stage | expected time on one A100 80 GB (25,000 files) | peak GPU (measured) | notes |
|---|---|---|---|
| 1. train the target classifier (first half of its layers, LoRA rank 128, 3 epochs = 8,913 updates, best checkpoint on a fixed 3% hold-out of `train.csv`) | about 1.75-2.3 h for a 3B target, about 4.5 h for 7B; capped at 10 h | 5.8 GiB (3B), 11.2 GiB (7B) | if the hold-out AUC is below 0.70 after 1,000 updates it restarts with a new seed (at most 3 restarts) |
| 2. score the files with the target classifier | a few minutes | | |
| 3. score the files with the five shipped classifiers, one model at a time | about 2-2.6 h | 37.2 GiB (largest helper) | measured on an H100: 15.6 min for 5,000 files |
| 4. rank within each language, average the six ranks, write `submission.csv` | seconds | | |

Everything fits the organisers' job (1x A100 80 GB, 128 GB RAM, 16 cores, 200 GB disk, 24 h).

**If something fails.** Every stage is guarded, so a `submission.csv` is always written:

- If training on the target fails for any reason, the error is printed (`TARGET STAGE FAILED`) and every file is
  scored with the untrained target instead (its mean token loss, fused with weight 0.25), so the target model stays
  part of every score. Only if that also fails does the run continue with the helpers alone.
- If a helper fails (for example out of memory), the error is printed (`HELPER <name> FAILED`) and the run
  continues with the remaining components.
- `submission.csv` is rewritten after every component that finishes, atomically, so even a hard crash later (the
  process being killed) leaves a complete file with the scores computed so far.
- If no component produces scores, a constant placeholder file is written and the run exits with an error.
- A missing `sample_id` / `content` column stops the run at the start with a clear message.

Models are loaded from local paths only; the target's architecture, depth and width are read from its config.
