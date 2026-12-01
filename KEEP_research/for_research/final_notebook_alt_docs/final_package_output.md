# Final package test: output and scores (2026-11-30)

`final_package/` was run end to end in the organisers' own container on an 80 GB-class GPU, with a stand-in
target model, and its output was submitted to the public leaderboard. The run passed every check.

## 1. How it was run

| item | setting |
|---|---|
| where | Sonic (UCD), Slurm job 1228631, node sonicgpu22, started 2026-11-30 11:23 GMT |
| container | the official image `ghcr.io/poisoned-chalice/poisoned-chalice-starter:icse-2027`, run with Apptainer: Python 3.12.3, torch 2.13.0, transformers 5.15.1, pandas 3.0.5, numpy 2.5.2 (the DelftBlue versions) |
| GPU | H100 NVL (94 GB) with PyTorch limited to 79 GiB, the usable memory of the organisers' A100 80 GB (test-only `sitecustomize.py`, not part of the package) |
| package | `final_package/` exactly as shipped: the 12 code / script / doc files are byte-identical to the local copy, and the job's first step verified all 62 data files against `SHA256SUMS` (`CHECKSUMS_OK`) |
| entry point | the package's own `run.sh`, unchanged |
| target model | `bigcode/starcoder2-3b` (the Stage-1 target, "a decoder only causal language model of a similar size") |
| test file | `validation.csv` with the `membership` column emptied: 5,000 files, the evaluation format |

Scripts and instructions to repeat it: `stage2_container_test/` (`run_final_test.sh`, `cap/sitecustomize.py`,
`HOW_TO_RUN.md`). Output files: `stage2_container_test/result_job1228631/` (`submission.csv`, `run.log`,
`job_1228631.log`, `work/` with each component's raw scores).

## 2. Result

The run finished with `RUN_EXIT=0` in 85.7 minutes.

| check | result |
|---|---|
| container | official image, versions as above |
| package integrity | `CHECKSUMS_OK`: all 62 shipped files match `SHA256SUMS` |
| `submission.csv` | format OK: `sample_id,membership_score`, 5,000 rows in input order, no missing values |
| components | all 6 ran (target + `cl34`, `ds33`, `ds67`, `qw14`, `qw32`); no stage failed, no fallback was used |
| score on the 2,500 revealed rows | S 0.746 (AUC 0.952, TPR@1% 0.549, novelty 0.540) |

This equals the 0.747 reported in the paper, with a freshly trained target, so the run in the container
reproduces the result.

## 3. Resources

| stage | time (H100) | peak GPU | peak RAM |
|---|---|---|---|
| target training (8,913 updates, 3 epochs) + scoring | 70.1 min | 5.8 GiB | 19.1 GiB |
| helper `cl34` (CodeLlama-34B) | 4.0 min | 37.2 GiB | 19.1 GiB |
| helper `ds33` (DeepSeek-Coder-33B) | 4.4 min | 37.1 GiB | 19.1 GiB |
| helper `ds67` (DeepSeek-Coder-6.7B) | 1.5 min | 8.6 GiB | 19.1 GiB |
| helper `qw14` (Qwen2.5-Coder-14B) | 2.0 min | 17.4 GiB | 19.1 GiB |
| helper `qw32` (Qwen2.5-Coder-32B) | 3.7 min | 36.3 GiB | 19.2 GiB |

Peak GPU memory was 37 GiB, under half of the A100's 80 GB. The 65 GiB seen in the earlier rehearsal came from a
memory leak between helpers, which was fixed afterwards; this run confirms the fix. Peak RAM was 19 GiB of the
128 GB allowed.

Target training: selection AUC 0.780 at update 1,000 (above the 0.70 restart guard, so no restart), 0.820 at the
end of epoch 1, 0.872 at the end of epoch 2, and 0.890 at the end (best checkpoint), at 0.45 s per update.

Expected time for the real run (A100 80 GB, roughly 1.5-2x slower than this H100, 25,000 files): target training
about 1.75-2.3 h, helpers and scoring about 2-2.6 h, so about 4-5 h in total, far inside the 24 h limit.

## 4. Score of each component (2,500 revealed rows)

From the raw scores in `work/`; novelty against loss, Min-K%, Min-K%++ and zlib on StarCoder2-3b, as in the paper.

| component | AUC | TPR@1% | novelty | S |
|---|---|---|---|---|
| target: StarCoder2-3b, trained in the run | 0.881 | 0.295 | 0.290 | 0.586 |
| helper `cl34` (CodeLlama-34B) | 0.936 | 0.367 | 0.363 | 0.649 |
| helper `qw32` (Qwen2.5-Coder-32B) | 0.928 | 0.384 | 0.378 | 0.653 |
| helper `qw14` (Qwen2.5-Coder-14B) | 0.935 | 0.389 | 0.383 | 0.659 |
| helper `ds33` (DeepSeek-Coder-33B) | 0.928 | 0.298 | 0.293 | 0.610 |
| helper `ds67` (DeepSeek-Coder-6.7B) | 0.912 | 0.318 | 0.313 | 0.613 |
| 5 helpers only (no target) | 0.954 | 0.537 | 0.528 | 0.741 |
| **fusion: target + 5 helpers (`submission.csv`)** | **0.952** | **0.549** | **0.540** | **0.746** |

Recomputing the fusion from the six component scores reproduces `submission.csv` exactly. The target alone
(0.586) is better than earlier StarCoder2-3b runs with the same setup (0.514), and adding it raises the fusion
from 0.741 to 0.746.

## 5. Public leaderboard

`submission.csv` from this run was submitted on 2026-11-30 (submission 59159374).

| file (all honest: no revealed label used anywhere) | public LB |
|---|---|
| fusion with StarCoder2-7b as target (2026-11-18) | 0.72828 |
| 5 helpers only (2026-11-18) | 0.72341 |
| **this test: fusion with StarCoder2-3b as target** | **0.71861** |

On the leaderboard this StarCoder2-3b target came out 0.005 below helpers-only, while the StarCoder2-7b target was
0.005 above it; on the revealed rows both targets add to the helpers. A difference of +-0.005 is within the noise
measured before, so the target slot moves the result only slightly either way, as the target-swap test also found
(0.70-0.71). Expected score on the hidden test: roughly 0.71-0.73, depending on the held-out model.

## 6. Not covered by this test

A held-out model other than StarCoder2-3b. The same job runs with another stand-in, for example Mellum-4b (the
2026 edition's held-out model), in about 1.5 h; the command is in `stage2_container_test/HOW_TO_RUN.md`.
