# All measured scores

Honest = scored on the 2,500 revealed validation rows that no component was trained on. S = 1/2 (AUC + novelty).
Per-language rank normalisation is applied to component scores before any mix.

## 1. Stage 1 public leaderboard progression (StarCoder2-3b target)

| step | public LB |
|---|---|
| loss-based / cross-scale attacks | 0.363 |
| linear probe on StarCoder2-15b activations (2.5k labelled rows) | 0.517 |
| probe on 20k train.csv rows, blended with the original probe | 0.600 |
| full 49k train.csv rows + blend | 0.635 |
| fine-tuned backbone probe + feature fusion | 0.701 |
| weighted multi-model ensemble | 0.709 |
| retrained backbone (ft3) + selective pooling | 0.737 |

These used the revealed validation labels in training or blending, so they are inflated (the public LB scores
all 5,000 rows; copying the 2,500 revealed labels alone scores 0.682). Details: docs/RESULTS.md, CHANGELOG.md.

## 2. Main solution: components and mixes (src/s3_components.py)

| component | AUC | TPR@1%FPR | S |
|---|---|---|---|
| cl34 CodeLlama-34B + adapter | 0.9361 | 0.342 | 0.6502 |
| qw32 Qwen2.5-Coder-32B + adapter | 0.9278 | 0.266 | 0.6509 |
| qw14 Qwen2.5-Coder-14B + adapter | 0.9355 | 0.371 | 0.6601 |
| ds33 DeepSeek-Coder-33B + adapter | 0.9276 | 0.274 | 0.6096 |
| ds67 DeepSeek-Coder-6.7B + adapter | 0.9122 | 0.313 | 0.6117 |
| target StarCoder2-7b LoRA | 0.8957 | 0.342 | 0.6239 |
| **5 helpers + target (main solution)** | **0.9531** | **0.544** | **0.7467** |
| 5 helpers, target removed | 0.9539 | 0.527 | 0.7408 |
| full rehearsal, fresh target trained in the run | 0.9524 | | 0.7314 |
| Kaggle leaderboard, honest mix file (all 5,000 rows), 2026-11-18 | | | 0.72828 |
| Kaggle leaderboard, same file + 2,500 revealed labels pasted in | | | 0.88990 |
| Kaggle leaderboard, 5 helpers only (target removed), honest | | | 0.72341 |

Other targets as the run-time LoRA (alone): SmolLM2-1.7B 0.557, StarCoder2-3b 0.514, Mellum-4b 0.516.
Adding Qwen3.5-27B (0.673 alone) or StarCoder2-15B (0.597 alone) to the mix lowered it: an equal-weight mix
saturates around 0.74. Target-weighted alternatives: product of target and helper mean ~0.718; 50/50
target vs helper mean ~0.721 (0.67-0.69 with weak targets).

## 3. Tuning sweep (DeepSeek-6.7B helper, baseline 0.615)

| variant | S |
|---|---|
| seed 1 / seed 2 | 0.635 / 0.609 (seed noise about +-0.013) |
| LoRA rank 16 / 128 | 0.628 / 0.622 |
| whitespace-normalised input | 0.622 |
| comments stripped | 0.613 |
| 75% of layers | 0.634 |
| middle-layer pooling | 0.579 |
| 3-seed average | 0.638 |
| 7-variant average | 0.652 alone, lowers the full mix |

Preprocessing and hyper-parameters move results by about the seed noise.

## 4. Data bias check (src/s2x_bias.py, no language model)

- Files mentioning the years 2022-24 are about 23% members.
- Surface-feature GBM (length, tabs, years, licence text): AUC 0.612. Character n-gram logistic regression:
  AUC 0.683. Nearest train neighbour label: AUC 0.52 (no train/validation leak). No exact duplicates in train.
- Main mix: AUC about 0.95 on bias-free slices, 0.9445 within shortcut-score deciles.

## Simple average vs weighted average of the six judges (2026-11-22, src/s6_weights.py)

Weights learned on a random half of the 2,500 revealed rows and scored on the other half, 30 stratified splits.
S here uses novelty against the competition's SERSEM / CalibratedProbs calls (the leaderboard-style metric), so it
is lower than the 0.747 computed against loss / Min-K / zlib.

| combination | S (held-out half) | AUC | TPR@1% |
|---|---|---|---|
| **simple average (used)** | **0.716 +- 0.017** | 0.953 | 0.546 |
| logistic-regression weights | 0.709 +- 0.021 | 0.954 | 0.526 |
| grid-search weights (best S on the fit half) | 0.689 +- 0.018 | 0.950 | 0.490 |
| best single judge | 0.603 +- 0.035 | 0.931 | 0.309 |
| simple average without one judge | 0.703 - 0.712 | | |

Grid-search weights beat the simple average in only 7% of splits (mean -0.027), and the chosen weights change a lot
between splits (sd 0.10-0.16 per judge): with 2,500 rows the weights fit noise in the top-1% region. Dropping any
judge lowers the score, so all six help. Conclusion: keep the simple average.
