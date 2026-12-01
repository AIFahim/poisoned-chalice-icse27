# Target-only solution, explained (work in progress)

Status 2026-11-18: the components are trained and measured; the single Stage-2 notebook that trains all of
them at run time is the next step. Best honest score so far on StarCoder2-3b (the Stage-1 target, and the same
size as the organisers' held-out model): **S 0.663**. The goal of 0.75 has not been reached.

---

## 1. The idea in one paragraph

Only the **target model** (the one the organisers attach) is used to score files. We build several **judges
from that one target model**, each trained a little differently, and **average their opinions**. No other
model runs at Stage 2. This is what the organiser explicitly allowed: fine-tuning the target on train.csv
labels and probing the target's hidden states are "fine" (his 2026-11 answer).

```
                     +--------------------------------------------------+
  files to score --> | judge A: target, LoRA classifier, all layers      | --> score_A --+
  (manifest)         | judge B: target, LoRA, all layers, + 20k teacher- | --> score_B --+--> rank per language
                     |          labelled extra files (distillation)      |               |    and average
                     | judge C: same as B with 60k extra files (optional)| --> score_C --+--> submission.csv
                     | judge D: probe on the target's hidden states      | --> score_D --+
                     +--------------------------------------------------+
                       every judge = the SAME target model, trained at run time
```

## 2. The judges

**LoRA classifier (judges A, B, C).** The same machinery as the 0.747 solution (`src/s2_lora.py`): the target
reads the first 512 tokens of a file; small trainable adjusters (LoRA, rank 128) are attached to all its
linear layers; a head (average over tokens -> LayerNorm -> one linear layer) turns that into one number.
Trained 3 epochs on train.csv (minus ~1 in 33 "selection rows" kept aside to pick the best checkpoint),
learning rate 5e-5. The one change that mattered: use **all of the target's layers** (`depth 1.0`) instead
of half: StarCoder2-3b went from 0.514 to 0.601.

**Distillation (judges B, C).** Five big public code models (the helpers of the 0.747 solution) scored 60,000
extra code files from last year's FSE-2026 dataset **once, offline** (`src/s4_teach.py`). Their combined
opinion (0.946 AUC on held-out train rows) becomes a soft label (a probability between 0 and 1) for each extra
file. The target judge then trains on train.csv + 20,000 (judge B) or 60,000 (judge C) of these files. At
Stage 2 only the target runs; we ship the labels file (73 MB), not the helper models. The extra files share no
exact content with train.csv or validation.csv (checked).

**Hidden-state probe (judge D).** The target reads each file once (no training of the target); we average its
hidden states at 4 depths over the first 512 tokens and over its 20% least-expected tokens, plus 9 loss
statistics, and train a small neural network (5 seeds averaged) on train.csv (`src/s4_probe.py`).

**Combining.** For each judge and each language, turn scores into ranks between 0 and 1, then average.

**Stuck-start protection.** About 1 in 5 LoRA trainings got stuck at the start in our experiments (selection
AUC ~0.6 at step 1,000 instead of ~0.76) and finished far worse. The training code now checks at step 1,000 and
restarts with a new seed if it is below 0.70 (`abort_below` in `src/s2_lora.py`).

## 3. Scores (StarCoder2-3b, honest = never trained on the scored rows)

| ensemble | revealed rows (2,500) | Kaggle leaderboard (5,000 rows) | training time (A100 40GB) |
|---|---|---|---|
| **A + B + C + D** (best) | **0.6631** (AUC 0.918) | **0.63368** | ~23 h - too close to the 24 h limit |
| A + B + A(75% layers) + D (light) | 0.6331 | not submitted | ~16 h |
| no distillation: A + A(75%) + A(1,024 tokens) + D | 0.6402 | 0.62421 | ~18 h |

Kaggle submissions 2026-11-18, files in `submissions/stage2_target_only/`:

| submission | what it is | leaderboard |
|---|---|---|
| `sub_tonly_kd_honest.csv` | without bias: best target-only ensemble, no labels used | **0.63368** |
| `sub_tonly_kd_withlabels.csv` | with bias: same ensemble with the 2,500 revealed labels pasted in | 0.85010 |
| `sub_tonly_pure_honest.csv` | no distillation (strictly target + train.csv only), no labels used | 0.62421 |

- The leaderboard is a bit below the revealed-row score because it also counts the 2,500 rows whose labels were
  never revealed; ~0.63 is the realistic expectation for new files.
- The 0.850 only shows how much leaked labels inflate a score. It says nothing about Stage 2.
- Distillation adds about +0.01 on the leaderboard (0.624 -> 0.634) and +0.02 on the revealed rows.

Training times are from Sonic (A100-PCIE-40GB): judge A ~290 min, B 401 min, C 648 min, probe ~60 min.

## 4. Same recipe on other targets (the organisers' model is unknown)

| target | single best judge | best target-only ensemble |
|---|---|---|
| StarCoder2-3b | 0.634 (distilled, 20k) | **0.663** |
| StarCoder2-7b | 0.628 (75% layers) | 0.660 |
| SmolLM2-1.7B | 0.621 (distilled, 60k) | 0.597 (without distillation) |
| Mellum-4b | 0.564 (probe) | 0.593 - its LoRA training fails often; under investigation |

## 5. What did not help (details: SCORES.md)

Reading 1,024 tokens, 5 epochs, rank 256, learning rate 1e-4, self-training on the scored files, training on
the revealed validation rows (cross-fitted: no gain), reading the end or middle of files, bigger probes,
combining with the target's raw loss/Min-K/zlib signals. Most knobs move results by less than the seed noise
(about +-0.013).

## 6. Still to do

1. Build the Stage-2 notebook: one run that trains judges A, B (and C if time allows), extracts and trains the
   probe, and combines, inside 24 h on one A100, with the stuck-start restart.
2. Rehearse it end to end on Sonic for StarCoder2-3b and one more target.
3. Fix Mellum's training failures.
4. Two versions as you asked: without the revealed validation rows (this one) and with them (cross-fitted
   tests so far show no gain from them).
