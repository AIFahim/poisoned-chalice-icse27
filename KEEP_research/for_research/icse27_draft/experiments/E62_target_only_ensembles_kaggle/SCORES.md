# Target-only campaign: every result (2026-11-09 to 2026-11-18)

Honest S on the 2,500 revealed validation rows (never trained on), unless the run trained on revealed rows
(`vf0` / `vf1`: trained on one md5 half, scored on the other 1,250). Runner: `src/s2x_ref.py` (LoRA) and
`src/s4_probe.py` (probe); blends: `src/s4_blend.py`; score files in `models/s2r/x/` (synced from Sonic).
Default LoRA: rank 128, lr 5e-5, 3 epochs, 512 tokens, depth 0.5.

## LoRA classifier on the target

| run | target | change | AUC | S | note |
|---|---|---|---|---|---|
| t_sc3b | StarCoder2-3b | baseline (depth 0.5) | 0.836 | 0.514 | |
| t2_sc3b_d75 | StarCoder2-3b | 75% of layers | 0.894 | 0.603 | |
| t2_sc3b_d100 | StarCoder2-3b | all layers | 0.894 | 0.601 | |
| t2_sc3b_d100_e5 | StarCoder2-3b | all layers, 5 epochs | 0.897 | 0.600 | |
| t2_sc3b_d100_l1024r | StarCoder2-3b | all layers, 1,024 tokens | 0.898 | 0.590 | first try got stuck (0.403) |
| t2_sc3b_d100_r256 | StarCoder2-3b | rank 256 | 0.873 | 0.562 | |
| t2_sc3b_d100_lr1e4 | StarCoder2-3b | lr 1e-4 | 0.601 | 0.322 | stuck |
| t2_sc3b_d100_tail | StarCoder2-3b | reads the last 2,000 characters | 0.824 | 0.519 | |
| t2_sc3b_ps10 | StarCoder2-3b | self-training on scored files | 0.875 | 0.585 | |
| t2_sc3b_d100_vf0 / vf1 | StarCoder2-3b | + revealed rows of the other half | 0.910 / 0.889 | 0.580 / 0.604 | no gain |
| **t3_sc3b_d100_kd20** | StarCoder2-3b | + 20k distillation files | 0.906 | **0.634** | |
| t3_sc3b_d100_kd60 | StarCoder2-3b | + 60k distillation files | 0.913 | 0.627 | |
| t_sc7b | StarCoder2-7b | baseline | 0.896 | 0.624 | |
| t2_sc7b_d75b | StarCoder2-7b | 75% of layers | 0.899 | 0.628 | |
| t2_sc7b_d100 | StarCoder2-7b | all layers | 0.899 | 0.620 | |
| t2_sc7b_l1024b | StarCoder2-7b | 1,024 tokens | 0.901 | 0.621 | |
| t2_sc7b_ps10b | StarCoder2-7b | self-training | 0.885 | 0.610 | |
| t2_sc7b_e5b | StarCoder2-7b | 5 epochs | 0.755 | 0.445 | stuck |
| t2_sc7b_vf0b / vf1b | StarCoder2-7b | + revealed rows of the other half | 0.904 / 0.874 | 0.616 / 0.603 | no gain |
| t3_sc7b_kd60 | StarCoder2-7b | + 60k distillation files | 0.909 | 0.625 | |
| t_smol17 | SmolLM2-1.7B | baseline | 0.870 | 0.557 | |
| t2_smol17_d100 | SmolLM2-1.7B | all layers | 0.885 | 0.587 | |
| t3_smol17_kd60 | SmolLM2-1.7B | + 60k distillation files | 0.902 | 0.621 | |
| t_mel4b | Mellum-4b | baseline | 0.834 | 0.516 | |
| t2_mel4b_d75 / d100 / d100b / tail / kd60 | Mellum-4b | various | 0.54-0.77 | 0.29-0.45 | all failed to train properly |

Runs on Sonic's L40S GPUs (StarCoder2-7b, Mellum) failed to learn; every later run used A100/H100 (the
organisers' GPU family). Stuck starts also happened on A100/H100; the step-1,000 restart now guards against
them.

## Hidden-state probe on the target

| run | target | AUC | S |
|---|---|---|---|
| p_sc3b | StarCoder2-3b | 0.862 | 0.520 |
| p_sc7b | StarCoder2-7b | 0.864 | 0.549 |
| p_mel4b | Mellum-4b | 0.879 | 0.564 |
| p_smol17 | SmolLM2-1.7B | 0.820 | 0.489 |
| variants (+mean pool, 2,048 wide x10 seeds, + revealed rows) | all | | within +-0.02 of the above |

## Ensembles (per-language rank average)

| ensemble | S |
|---|---|
| **StarCoder2-3b: kd20 + kd60 + d100 + probe** | **0.6631** |
| StarCoder2-3b: kd20 + kd60 + d100 + d75 + probe | 0.6596 |
| StarCoder2-3b: d100 + d75 + l1024r + probe (no distillation) | 0.6402 |
| StarCoder2-3b: kd20 + d100 + d75 + probe (light, ~16 h) | 0.6331 |
| StarCoder2-3b: d100 + d75 + probe | 0.6170 |
| StarCoder2-7b: baseline + d100 + d75 + probe | 0.6604 |
| SmolLM2-1.7B: d100 + baseline | 0.5971 |
| Mellum-4b: baseline + probe (30/70) | 0.5932 |
| StarCoder2-3b classifier + target attack signals (loss, Min-K, zlib) | +0.01 at best |

## Kaggle leaderboard (2026-11-18)

| file | leaderboard |
|---|---|
| sub_tonly_kd_honest.csv (best StarCoder2-3b ensemble, no labels) | 0.63368 |
| sub_tonly_kd_withlabels.csv (same + revealed labels pasted in) | 0.85010 |
| sub_tonly_pure_honest.csv (no distillation, no labels) | 0.62421 |

## Data checks

- No pair structure in validation: near-duplicate files are rare (59 pairs at similarity >= 0.5) and their
  labels look random; every language has 1,000 files and ~49% members.
- FSE-2026 distillation pool: 652,499 files, no exact content overlap with train.csv or validation.csv.
- Teacher (5 helpers): selection AUC 0.946.

## Kaggle notebook: research methods, target model only (2026-11-19)

Notebook `aifahim/alienx-target-only` v2 (private), built by `kaggle/build_s5_nb.py` from `src/s5_worker.py` +
`src/s5_main.py`. StarCoder2-3b only, competition files only, 2x T4, 4.4 h. Trained on a 16,000-row train.csv sample
(70% fit / 15% layer selection / 15% blend weight); revealed rows only reported. "In-notebook S" uses novelty
against the competition's SERSEM and CalibratedProbs columns. Files: `submissions/stage2_kaggle_target_only/`.

| method | AUC | TPR@1% | in-notebook S | Kaggle leaderboard |
|---|---|---|---|---|
| **final blend** (0.7 probes + 0.3 all scalar families; notebook submission) | 0.788 | 0.118 | 0.438 | **0.44318** |
| SERSEM-style probe: every layer x 3 poolings, top-5 layers (mean 22/21/19/20, entropy 15) | 0.781 | 0.086 | 0.420 | 0.43794 |
| probe top-5, mean pooling only | 0.776 | 0.069 | 0.414 | 0.42685 |
| probe top-5, entropy-weighted pooling only | 0.767 | 0.070 | 0.411 | 0.42319 |
| probe top-5, syntax-weighted pooling only (comments 10, strings 5, long identifiers 3) | 0.740 | 0.072 | 0.400 | 0.41096 |
| GBM, all scalar families + GDS | 0.699 | 0.096 | 0.387 | 0.38265 |
| GBM, loss-curve shape (CAMIA) | 0.668 | 0.070 | 0.363 | 0.36047 |
| GBM, loss family + syntax-weighted | 0.641 | 0.055 | 0.343 | 0.33790 |
| GBM, attention statistics | 0.640 | 0.053 | 0.341 | 0.34080 |
| GBM, LoRA gradients (GDS) | 0.627 | 0.024 | 0.323 | 0.32543 |
| GBM, ReCaLL + repeat | 0.597 | 0.029 | 0.311 | 0.29942 |
| GBM, identifier renaming | 0.594 | 0.029 | 0.309 | 0.29728 |

The in-notebook S tracks the leaderboard closely, so the leaderboard's novelty term appears to use reference
calls like the SERSEM / CalibratedProbs columns. These methods stay well below the LoRA-classifier ensemble on
the same target (leaderboard 0.62421 without distillation): frozen-feature probes on 11k rows cannot match
fine-tuning the target on 47k rows.

## Kaggle notebook with a LoRA classifier on the target (2026-11-19)

Notebook `aifahim/alienx-target-only-lora` v2 (private): reuses the saved features of the run above, then trains a
LoRA classifier on StarCoder2-3b over both T4s (all layers, 256 tokens, rank 128, 2 epochs = 5,530 steps at 4.0
s/step, 6.2 h; selection AUC 0.743 at step 1,000 -> 0.859 at the end, no stuck start). Trained on train.csv minus
the es / st rows; blend weights chosen on st only. Total 6.5 h. Files: `submissions/stage2_kaggle_target_only_lora/`.

| method | AUC | TPR@1% | in-notebook S | Kaggle leaderboard |
|---|---|---|---|---|
| **LoRA classifier on the target alone** | 0.866 | 0.277 | 0.549 | **0.55815** |
| final blend (st-fold weights: 0 probes, 0.2 scalar families, 0.8 LoRA; notebook submission) | 0.866 | 0.247 | 0.537 | 0.54121 |

The other method files of this run are identical to the previous run (same features and seeds), so they were not
resubmitted. On the leaderboard the T4 LoRA (0.558) is below the A100 LoRA ensembles (0.624 without distillation),
which train 3 epochs on 512 tokens and combine several runs; the blend weights picked on the small st fold were
slightly worse than LoRA alone.
