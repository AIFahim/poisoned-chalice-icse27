# Experiment log for the paper (main solution, S 0.747)

Everything below was measured on the 2,500 revealed validation rows, which no component was trained on, with
the competition metric S = 1/2 (AUC + novelty). Regenerate the tables with
`python src/s3_inventory.py <score dir> data/validation.csv scores_attacks_full.csv` (score files and adapters:
`models/s2r/x/`, `models/s2r/refadapters/`, `models/s2r/ckpt/`).

## 1. Setup shared by every helper

- Data: train.csv (49,040 rows, 50% members) minus 1/33 of rows (md5(sample_id) % 33 == 0) held out to pick the
  best checkpoint; 8,913 optimisation steps for 3 epochs.
- Model: decoder cut to the first half of its layers (depth 0.5), LoRA on all attention + MLP projections,
  mean-pooled last hidden state -> LayerNorm -> linear head (without the LayerNorm the head does not learn: hidden
  states have outlier dimensions). bf16, first 512 tokens of each file.
- Default: rank 64, lr 5e-5, 3 epochs, no hard-negative weighting. Built-in LoRA (no peft dependency).
- Fusion: per-language rank normalisation of each component, then the plain mean.

## 2. Every trained adapter

| adapter | base model | rank | lr | len | depth | other | sel. AUC | best step | train min |
|---|---|---|---|---|---|---|---|---|---|
| cl34 | CodeLlama-34B | 64 | 5e-5 | 512 | 0.5 | | 0.9217 | 6000 | 973 |
| qw32 | Qwen2.5-Coder-32B | 64 | 5e-5 | 512 | 0.5 | | 0.9248 | 5942 | 958 |
| ds33 | DeepSeek-Coder-33B | 64 | 5e-5 | 512 | 0.5 | | 0.9240 | 6000 | 987 |
| qw14 | Qwen2.5-Coder-14B | 64 | 5e-5 | 512 | 0.5 | | 0.9219 | 5942 | 438 |
| q35_27 | Qwen3.5-27B | 64 | 5e-5 | 512 | 0.5 | stopped at 6,700 steps | 0.9148 | 3000 | 1083 |
| sc15 | StarCoder2-15B | 64 | 5e-5 | 512 | 0.5 | | 0.9099 | 7000 | 474 |
| ds67 | DeepSeek-Coder-6.7B | 64 | 5e-5 | 512 | 0.5 | | 0.9139 | 8000 | 217 |
| target sc7b | StarCoder2-7b | 128 | 5e-5 | 512 | 0.5 | stage-2 recipe | 0.9020 | 8286 | 256 |

"sel. AUC" = AUC on the held-out 1/33 of train.csv. Training ran on the Sonic cluster (UCD).

## 3. Honest validation score of every saved score file

| score file | AUC | TPR@1%FPR | S (raw) | S (per-language rank) |
|---|---|---|---|---|
| cl34_pre | 0.9361 | 0.342 | 0.6509 | 0.6502 |
| cl34_pre_c4 (score 4 chunks) | 0.9272 | 0.340 | 0.6371 | 0.6340 |
| qw32_pre | 0.9278 | 0.266 | 0.5898 | 0.6509 |
| qw14_icse | 0.9355 | 0.371 | 0.6666 | 0.6601 |
| q35_27_icse | 0.9135 | 0.427 | 0.6682 | 0.6733 |
| ds33_icse | 0.9276 | 0.274 | 0.6024 | 0.6096 |
| sc15_icse | 0.9067 | 0.290 | 0.5968 | 0.5975 |
| ds67_icse (baseline) | 0.9122 | 0.313 | 0.6154 | 0.6117 |
| ds67_icse_chk (reloaded checkpoint) | 0.9122 | 0.313 | 0.6154 | 0.6117 |
| ds67_icse_c4 (score 4 chunks) | 0.8945 | 0.228 | 0.5737 | 0.5669 |
| ds67_seed1 | 0.9123 | 0.329 | 0.6353 | 0.6182 |
| ds67_seed2 | 0.9095 | 0.300 | 0.6089 | 0.6098 |
| ds67_r16 | 0.9066 | 0.315 | 0.6277 | 0.6101 |
| ds67_r128 | 0.9141 | 0.323 | 0.6221 | 0.6260 |
| ds67_lr1e4 | 0.9126 | 0.260 | 0.5951 | 0.6014 |
| ds67_len256 | 0.9013 | 0.315 | 0.6104 | 0.6135 |
| ds67_d75 (75% of layers) | 0.9153 | 0.382 | 0.6340 | 0.6458 |
| ds67_hn3 (hard negatives x3) | 0.9052 | 0.297 | 0.6187 | 0.6079 |
| ds67_randwin (random 512-token window) | 0.8893 | 0.270 | 0.5849 | 0.5776 |
| ds67_poolmid (middle-layer pooling) | 0.8868 | 0.258 | 0.5794 | 0.5694 |
| ds67_nocomment (comments stripped) | 0.8989 | 0.246 | 0.6133 | 0.5744 |
| ds67_ws (whitespace normalised) | 0.9083 | 0.287 | 0.6217 | 0.5953 |
| t_sc7b (target StarCoder2-7b) | 0.8957 | 0.342 | 0.6183 | 0.6239 |
| t_smol17 (target SmolLM2-1.7B) | 0.8695 | 0.239 | 0.5786 | 0.5568 |
| t_mel4b (target Mellum-4b) | 0.8343 | 0.198 | 0.5352 | 0.5159 |
| t_sc3b (target StarCoder2-3b) | 0.8361 | 0.188 | 0.5182 | 0.5141 |

AUC and TPR are shown for the per-language-ranked version.

## 4. Mixes

| mix | AUC | TPR@1%FPR | S |
|---|---|---|---|
| **cl34 + qw32 + qw14 + ds33 + ds67 + target sc7b** | **0.9531** | **0.544** | **0.7467** |
| same 5 helpers without the target | 0.9539 | 0.527 | 0.7408 |
| + q35_27 or + sc15 | | | lower (equal-weight mix saturates ~0.74) |
| target-weighted: product of target and helper mean | | | ~0.718 |
| target-weighted: 50/50 target vs helper mean | | | ~0.721 (0.67-0.69 with weaker targets) |
| full Stage-2 rehearsal, target trained inside the run | 0.9524 | | 0.7314 |

## 5. What the ablations show

- Seed noise is about +-0.013 S (ds67 seeds 0/1/2: 0.615 / 0.635 / 0.609 raw), so most single-knob changes are
  within noise: rank 16/128, lr 1e-4, 256 tokens, hard negatives.
- Clearly worse: scoring several chunks per file (c4: -0.02 to -0.04), random training windows (-0.03),
  middle-layer pooling (-0.04), stripping comments (-0.04 ranked) - comments carry signal.
- Mildly better: keeping 75% of the layers (+0.03 ranked) at 1.5x training cost.
- Averages: 3 ds67 seeds 0.638; 7 ds67 variants 0.652 alone, but they lower the full mix.
- Gains come from adding different strong base models, not from tuning one.

## 6. Data bias check (src/s2x_bias.py, no language model)

- Files mentioning the years 2022-24 are about 23% members (non-members skew newer).
- Surface-feature GBM (length, tabs, years, licence text) AUC 0.612; character n-gram logistic regression AUC
  0.683 (TPR@1% about 7%); nearest train neighbour label AUC 0.52 (no train/validation leak); no exact
  duplicates in train.
- The mix keeps AUC about 0.95 on bias-free slices and 0.9445 within shortcut-score deciles, so the model
  signal is not just the shortcuts.

## 7. Packaging and rehearsal

- Trimming (src/s2x_trim.py): only the layers the adapters use are stored; rank correlation with the full
  models 1.0000, identical AUC. Package 121 GB (CodeLlama 31.9, Qwen-32B 32.0, Qwen-14B 15.2, DeepSeek-33B 31.5,
  DeepSeek-6.7B 6.5 GiB).
- Rehearsal (src/s2x_stage2.py, offline, fresh process): target StarCoder2-7b trained in 4.4 h on an A100-40GB
  (8,913 steps, selection AUC 0.897, peak 11.2 GiB GPU, 7.2 GiB RAM); helpers scored in 15.5 min on an H100
  (peak GPU 37-65 GiB, RAM 12 GiB); final S 0.7314, AUC 0.9524. A 40 GB A100 runs out of memory on CodeLlama-34B.
- A GPU memory leak between helpers was fixed after the rehearsal (expected peak about 47 GB).

## 8. Earlier Stage-2 history (before the helper models)

- Leave-one-model-out rehearsal of a runtime probe on target hidden states (head + Min-K pools, bagged MLP):
  honest S StarCoder2-3b about 0.53, Mellum-4b 0.57, SmolLM2-1.7B 0.51, SmolLM3-3B 0.49. A probe tuned on the
  2,500 revealed rows hurt by about 0.02 when cross-fitted honestly.
- Runtime LoRA on the target needs the LayerNorm head; on Mellum, 0.7 LoRA + 0.3 probe gave S 0.659 vs 0.568
  for the probe alone.
- Kaggle T4 entry v1 (probe only, 151 min) scored public LB 0.58390; v08 (rank 128, lr 5e-5, 2 epochs) 0.68064.
  The leaderboard includes the revealed rows: an honest re-run scored 0.592 vs 0.734 when training on them.

## 9. Stage 1 (leaderboard, StarCoder2-3b)

0.363 (loss / cross-scale attacks) -> 0.517 (activation probe, StarCoder2-15b) -> 0.600 (20k train rows +
blend) -> 0.635 (49k rows) -> 0.701 (fine-tuned backbone + fusion) -> 0.709 (weighted ensemble) -> 0.737 (ft3 +
selective pooling). Full write-up: docs/RESULTS.md, CHANGELOG.md, docs/submission_report.html, WRITEUP.md.
