# Poisoned Chalice (team AlienX) - experiment report

Status as of 2026-10-26. Stage 1 history is in docs/RESULTS.md and CHANGELOG.md; this file covers
the whole arc briefly and the Stage 2 work in detail.

## 1. The task and the metric

- Decide, for each code file, whether it was in the target model's training data ("member").
- Score: S = 1/2 (AUC + novelty). Novelty = true positives at 1% false-positive rate, each weighted
  by (1 - k/4), where k = how many of the 4 reference attacks (neg_loss, mink20, mink20pp, zlib on
  StarCoder2-3b) already catch that row. So we are rewarded for catching members the standard
  attacks miss.
- Stage 2: the organisers run our pipeline on their own hardware, on new files, with a target model
  they do not disclose.

## 2. Stage 1 leaderboard progression (summary)

| step | public LB |
|---|---|
| loss-based / cross-scale attacks | 0.363 |
| linear probe on StarCoder2-15b activations (2.5k labelled rows) | 0.517 |
| probe trained on 20k train.csv rows, blended with the original probe | 0.600 |
| full 49k train.csv rows + blend | 0.635 |
| fine-tuned backbone probe + feature fusion | 0.701 |
| weighted multi-model ensemble | 0.709 |
| retrained backbone (ft3) + selective pooling | 0.737 |

Details, negatives and blend weights: docs/RESULTS.md, CHANGELOG.md, docs/submission_report.html.

## 3. Stage 2 rules we are working under (organiser answers, topic 744892)

- Hardware: 1x A100 80GB, 128 GB RAM, 16 CPU, 200 GB disk, 24 h, internet off,
  container ghcr.io Poisoned-Chalice/poisoned-chalice-starter.
- The 5 GB limit applies only to the upload form; bigger packages can be linked.
- Pre-trained adapters are allowed. Helper ("reference") models trained on train.csv labels and
  combined with the target's scores are allowed.
- Not allowed: "a pipeline that would still work with the target model removed".
- The target model is not disclosed.
- Rule 5.d bans lookup / dedup / corpus matching. We use none of it.

## 4. Honest evaluation setup

- All numbers below are on the 2,500 revealed validation rows, and no component was ever trained on
  those rows.
- Each component's scores are rank-normalised per language ("langnorm"), then averaged.
- Leaderboard-style scoring is inflated: copying the revealed half's labels gives about 0.895, while
  the honest score of the same mix is 0.747. Use the honest numbers for Stage 2 planning.

## 5. Stage 2 experiments

### 5.1 Helper models (LoRA classifier, first half of the layers, mean-pooled, LayerNorm + linear head)

| component | honest S alone |
|---|---|
| target StarCoder2-7b (fresh LoRA) | 0.624 |
| target SmolLM2-1.7B | 0.557 |
| target StarCoder2-3b | 0.514 |
| target Mellum-4b | 0.516 |
| Qwen2.5-Coder-14B (qw14) | 0.667 (0.660 langnorm) |
| Qwen3.5-27B (q35_27) | 0.673 langnorm |
| StarCoder2-15B (sc15) | 0.597 |
| DeepSeek-Coder-6.7B (ds67) | 0.615 |
| CodeLlama-34B, Qwen2.5-Coder-32B, DeepSeek-Coder-33B | used in the mix (see 5.3) |

### 5.2 Tuning sweep on DeepSeek-6.7B (baseline 0.615)

| variant | S |
|---|---|
| seed 1 / seed 2 | 0.635 / 0.609 (seed noise is about +-0.013) |
| LoRA rank 16 | 0.628 |
| LoRA rank 128 | 0.622 |
| whitespace-normalised input | 0.622 |
| comments stripped | 0.613 |
| 75% of layers | 0.634 |
| middle-layer pooling | 0.579 |
| 3-seed average | 0.638 |
| 7-variant average | 0.652 alone, but it lowers the full mix |

Conclusion: preprocessing and hyper-parameters move results by about the seed noise. The gains come
from adding different strong models, not from tuning one model.

### 5.3 Ensembles

| mix | S | AUC | TPR@1%FPR |
|---|---|---|---|
| **cl34 + qw32 + qw14 + ds33 + ds67 + target sc7b (best)** | **0.7467** | 0.953 | 0.544 |
| best + q35_27 or + sc15 | lower | | |
| helpers only (no target) | 0.741 | | |
| target-weighted: product of target and helpers | ~0.718 | | |
| target-weighted: 50/50 target vs helper mean (sc7b target) | ~0.721 | | |
| same, with weak targets (SmolLM2 / sc3b / Mellum) | 0.67-0.69 | | |

The equal-weight mix saturates at about 0.74: adding more helpers dilutes it.

### 5.4 Bias check on the data (src/s2x_bias.py, no models)

- Year bias: files mentioning 2022-24 are about 23% members.
- Surface-feature GBM (length, tabs, years, licence text...): AUC 0.615.
- Character n-gram logistic regression: AUC 0.682, TPR@1% about 7%.
- Nearest train neighbour label: AUC 0.52, so no train/val leakage.
- The ensemble keeps AUC about 0.95 on bias-free slices and 0.9445 within shortcut-score deciles.
- Conclusion: validation is close to unbiased. The honest Stage 2 expectation is about 0.70-0.75.
- No exact duplicates in train.

### 5.5 Packaging: trimming the helpers (src/s2x_trim.py)

The adapters only use the first half of each model's layers, so the package stores only those
layers. Rank correlation with the untrimmed models is 1.0000 and AUC is identical.

| helper | layers kept | size |
|---|---|---|
| cl34 CodeLlama-34B | 24/48 | 31.9 GiB |
| qw32 Qwen2.5-Coder-32B | 32/64 | 32.0 GiB |
| qw14 Qwen2.5-Coder-14B | 24/48 | 15.2 GiB |
| ds33 DeepSeek-Coder-33B | 31/62 | 31.5 GiB |
| ds67 DeepSeek-Coder-6.7B | 16/32 | 6.5 GiB |
| total package | | 121 GB (fits the 200 GB disk) |

### 5.6 Full Stage 2 rehearsal (src/s2x_stage2.py, run on Sonic)

| stage | result |
|---|---|
| target StarCoder2-7b LoRA trained from scratch (A100-40GB) | 4.4 h, 8,913 steps, selection AUC 0.897, peak GPU 11.2 GiB, RAM 7.2 GiB |
| 5 helpers scored (H100; the A100-40GB ran out of memory on cl34) | 15.5 min, peak RAM 12 GiB, peak GPU 37-65 GiB |
| final submission file | **S 0.7314, AUC 0.9524** |
| fresh target vs original target | S 0.610 vs 0.618 (training noise) |

- A GPU memory leak between helpers (an old closure kept the previous model alive) was fixed;
  expected peak after the fix is about 47 GB. The fix is not yet re-tested.
- Total runtime is about 5 h, well inside 24 h, and it fits an 80 GB A100.

## 6. Open issue: is the mix compliant?

The helpers alone (0.741) score almost the same as the full mix (0.747). So the mix may count as
"would still work with the target removed". A question was posted to the organiser on 2026-10-25:
https://www.kaggle.com/competitions/poisoned-chalice-icse27/discussion/744892#3544435

- If helpers-heavy is fine: ship the 0.747 mix.
- If the target must dominate: ship a target-weighted mix (about 0.72 with a strong target, 0.67-0.69
  with a weak one).

## 7. Where everything is (all copied to this PC, verified against Sonic)

| what | local path |
|---|---|
| code | src/ (s2x_stage2.py, s2x_trim.py, s2x_ref.py, s2x_bias.py, s2_lora.py ...) |
| Sonic job scripts | scripts/sonic/ |
| shippable package (5 trimmed helpers + adapters), 60 files, 121 GB | models/s2pkg/ |
| all adapters, checkpoints, scores, features, rehearsal output, 225 files, 49 GB | models/s2r/ |
| Sonic job logs / Sonic code backup | models/sonic_mia_s2r/, models/sonic_mia_src/ |

scripts/sync_ckpts.sh (cron, every 20 min) keeps these in sync with Sonic.

## 8. Next steps

1. Wait for Ali's answer, then choose the blend (section 6).
2. Build the final entry: one command, README, optional --extra-labels with the revealed
   validation rows.
3. Re-run the helper stage to confirm the memory-leak fix (expect peak about 47 GB).
4. Paper for the ICSE 2027 competition track: due 4 Dec 2026 (AoE).
