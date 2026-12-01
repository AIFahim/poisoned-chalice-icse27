# Stage 2 entry - public LB of each artifact (StarCoder2-3b = Stage 1 target)

Each score comes from the notebook's own output CSV, i.e. the artifact Stage 2 will re-run.

| run | where | what | runtime | public LB |
|---|---|---|---|---|
| entry v1 | Kaggle T4x2 | probe only (1024-token pools) | 151 min | 0.58390 |
| k01 on Kaggle | Kaggle T4x2 | ONE data-parallel LoRA (r64, 2.1 ep), hardneg, w=0.5 | 492 min | **0.62270** |
| v06 on Kaggle | Kaggle T4x2 | 2 independent LoRA (1.1 ep each), hardneg, w=0.3 | 499 min | 0.59937 |
| entry v3 | Kaggle T4x2 | probe + 2x LoRA (1.1 epoch each), adaptive w=0.3 | 498 min | **0.60323** |

## Variants (run on Sonic in notebook mode; V100 = fp16 path like T4, L40S = A100-class)
| variant | GPU | LoRA sel AUC vs probe | weight | public LB |
|---|---|---|---|---|
| v06_lora_hardneg | L40S (2 full epochs) | 0.8266 vs 0.8445 | 0.5 | **0.63399** |
| v07_lora_wholefile | L40S (2 full epochs) | 0.8028 vs 0.8445 | 0.3 | 0.61789 |
| v03_lora_3ep | L40S (3 full epochs) | **0.8579 vs 0.8445** | 0.7 | **0.67027** |
| v25_r128_len256_6ep_hn | L40S full budget (rank 128, 256 tok, 6 ep, hardneg) | 0.8659 vs 0.8445 | 0.7 | 0.70969 |
| v24_r128_8ep_hn | L40S (rank 128, 8 ep, hardneg; best ckpt at ~4 ep) | 0.8828 vs 0.8445 | 0.7 | 0.71846 |
| v19_r128_5ep_hn | L40S (rank 128, lr 5e-5, 5 ep, hardneg) | **0.8825 vs 0.8445** | 0.7 | **0.74479** |
| v21_r128_5ep | L40S (rank 128, lr 5e-5, 5 ep, no hardneg) | **0.8895 vs 0.8445** | 0.7 | 0.72151 |
| v20_r128_3ep_hn_ctx1024 | L40S (rank 128, 3 ep, hardneg, 1024 tok) | 0.8825 vs 0.8450 | 0.7 | 0.71885 |
| v22_r128_3ep_ctx1024 | L40S (rank 128, 3 ep, 1024 tok) | 0.8842 vs 0.8445 | 0.7 | 0.69660 |
| v23_r128_3ep_selftrain | L40S (v17 + self-training on 10%+10% confident eval files) | 0.8725 vs 0.8445 | 0.7 | 0.69505 (no gain) |
| v17_r128_3ep | L40S (rank 128, lr 5e-5, 3 ep, no hardneg) | **0.8810 vs 0.8445** | 0.7 | **0.71412** |
| v18_r256_lr7_2ep | L40S (rank 256, lr 7e-5) | 0.6501 vs 0.8445 (diverged) | 0.0 -> probe only | not submitted |
| v16_r128_3ep_hn | L40S (rank 128, lr 5e-5, 3 ep, hardneg) | **0.8750 vs 0.8450** | 0.7 | **0.70770** |
| v08_lora_r128 | A100 (2 epochs, rank 128, lr 5e-5) | **0.8720 vs 0.8450** | 0.7 | **0.68064** |
| v09_lora_2runs | V100 (2 seeds x half budget) | 0.8375 vs 0.8436 | 0.5 | 0.63544 |
| v15_3ep_hn_ftprobe | L40S (3ep, hardneg, + probe on adapted states; w probe/LoRA/ft .18/.35/.48) | 0.8490 vs 0.8445 | - | 0.67201 |
| v04_lora_ctx1024 | L40S (2 epochs, 1024 tok) | 0.8400 vs 0.8445 | 0.5 | 0.64266 |

## Research-only ensembles of variant CSVs (not single artifacts)
| blend | public LB |
|---|---|
| rank-avg v03+v06 | 0.65458 |
| rank-avg 2*v03+v06 | 0.65816 |
| rank-avg v03+v06+v07 | 0.63897 |
Conclusion: blending weaker variants does not beat v03 alone (0.670); the training recipe dominates.

## Feature-family CV (5-fold OOF, 51.5k rows, StarCoder2-3b; S proxy)
| features | AUC | TPR@1% | S |
|---|---|---|---|
| base (head+mink+scalars) | 0.8547 | 0.217 | 0.532 |
| + ffn/hist/grad scalars | 0.8550 | 0.217 | 0.533 |
| gradient-norm profile alone | 0.5751 | 0.026 | 0.300 |
| avg(base, base+rich+small) | 0.8634 | 0.230 | 0.543 |
Conclusion: gradient / FFN / histogram features add ~+0.01 S at best; not worth a backward pass in the T4 budget.
| base (FSD run's folds, 2k FSD rows excluded) | 0.8500 | 0.193 | 0.519 |
| + FSD deltas (target fine-tuned on 2k non-members) | 0.8534 | 0.199 | 0.523 |
| FSD deltas alone | 0.6571 | 0.046 | 0.348 |
Conclusion: FSD alone beats loss attacks (AUC .657 vs ~.56) but adds only +0.004 S on top of the probe.

## LB noise note
3-epoch rank-128 variants span 0.697-0.719 with no consistent effect of context or hard negatives -> treat
differences < ~0.02 as noise. Robust levers so far: LoRA rank 128 (+~0.04 at 2 ep) and training length
(2 ep .681 -> 3 ep ~.71 -> 5 ep .72-.745).

## T4x2-budget emulation on one L40S (PC_BUDGET_HOURS=2.4 -> ~1.6 h LoRA ~= 6.5 h of T4x2 data-parallel LoRA)
| variant | LoRA steps / sel AUC | public LB |
|---|---|---|
| e1 rank 128, hardneg (~2.2 ep) | 6772 steps / 0.8465 | 0.65708 |
| e2 rank 128, lr 1e-4 | diverged (0.64) -> probe-dominated | not submitted |
| e3 rank 128, depth 0.33 (full 3 ep, 0.55 s/step) | 0.8085 (worse than depth 0.5) | not submitted |
| e4 rank 128, hardneg, LoRA max_len 384 (more epochs in budget) | 0.8695 | **0.70615** |
| k02 on 2xV100 (DP, rank 128, global batch 32, lr 7e-5, no grad-ckpt) | 0.8555 (3 full ep) | 0.65695 - doubling the batch halves updates/epoch; fixed in k03 (global batch 16 split across GPUs) |
| e1 vs e4: LoRA max_len 512 -> 384 at T4 budget | 0.8465 -> 0.8695 | 0.657 -> **0.706** |
| v24 8 epochs (L40S): best ckpt at ~4 ep | 0.8828 | 0.71846 - training length saturates ~4-5 ep |
| e5 rank 128, hardneg, LoRA max_len 256 | 0.8707 | **0.73406** |
| e8 replicate of e5 (256 tok, no hardneg) | 0.8720 | 0.72429 (e5 reproducible ~0.72-0.73) |
| e6 rank 128, LoRA max_len 384, no hardneg | 0.8708 | 0.70136 (hardneg neutral) |
| k03 on 2xV100 (DP split global batch 16, rank 128, len 384, hardneg, 2.6h) | 0.8542 | 0.67260 |
| e7 rank 128, hardneg, LoRA max_len 192 | 0.8566 | 0.69935 (256 is the sweet spot) |

## IMPORTANT: the public LB scores ALL 5,000 validation rows, including the 2,500 revealed ones
Diagnostic (user-approved): revealed labels copied on the public half, constant 0.5 on the hidden half,
no model at all -> **LB 0.68209** (expected ~0.25 if only hidden rows were scored; analytic value for
"revealed perfect, hidden blank" = 1/2(0.875 + 0.49) = 0.68).
Consequences:
- Any model trained on the revealed rows is partly graded on its own training rows -> all our LB numbers
  (and fire's 0.77/0.82; their public script injects the revealed labels by default) are inflated.
- Stage 2 (private files, no labels) has no such boost -> use the honest held-out rehearsal
  (~0.57-0.66 S depending on stand-in model) as the Stage-2 estimate.
- Relative comparisons between our variants remain informative (same inflation for all).
- LB-only (user-requested), NOT a method result: revealed labels on the public half + v19 predictions on the
  hidden half -> **0.84451** (public #1, above fire's 0.82556). ~0.68 of it is the copied labels alone.
  Must not be reported as the replication-package Stage-1 score; useless for Stage 2.
- LB-only (user-requested): revealed labels + old Stage-1 blend `sub_z2_cl05_c40` (non-target models) on the
  hidden half -> **0.88560**. Since the revealed half is identical across injected files, injected-LB differences
  measure HIDDEN-HALF skill only: old blend 0.8856 > v19 0.8445 -> non-target backbones (CodeLlama-34B etc.)
  still carry more unseen-file signal than the target-only notebook (but are a Rule 5.d risk for Stage 2).
| k04 FINAL-T4 candidate on 2xV100 (DP split, rank 128, len 256, hardneg, 2.6h; pre-holdout notebook) | 0.8648 | 0.71275 |

## HONEST runs (PC_HOLDOUT_EVAL=1: no evaluation file used for training -> LB measures unseen data, like Stage 2)
| run | recipe | leaky equivalent | honest public LB |
|---|---|---|---|
| h1 | T4 budget, rank 128, LoRA 256 tok, hardneg | e5 .734 / e8 .724 | **0.59170** |
| h2 | T4 budget, rank 128, LoRA 512 tok, hardneg | e1 .657 | 0.56549 |
Leak inflation ~0.14. Honest level ~0.57-0.59 matches the leave-one-model-out rehearsal estimate.
256-token windows survive honestly (+0.026).
| h3 | full budget, rank 128, 5 ep, hardneg | (leaky v19 .745) | 0.53414 (overfits honestly; LoRA sel .837 < probe) |
| h4 | full budget, rank 128, 3 ep | (leaky v17 .714) | 0.58601 |
Honest target-only plateau ~0.59 on SC2-3b. "More epochs" was a leak artifact (memorising revealed rows).

## Multi-model honest matrix (A = target-only, B = target + fixed CodeLlama-34B reference; no eval rows in training)
| hidden-model stand-in | A honest LB | B honest LB | B details |
|---|---|---|---|
| StarCoder2-3b | 0.586 (h4) | **0.66463** | ref sel AUC 0.932 vs target-side 0.910 -> ref weight 0.6 |
| SmolLM2-1.7B | pending | **0.65470** | ref sel AUC 0.933 vs target-side 0.899 -> ref weight 0.75 |
| Mellum-4B | running | 0.63245 | ref sel AUC 0.934 vs target-side 0.903 -> ref weight 0.75 |
| StarCoder2-7b | pending | running | |

### Matrix results (all honest)
| hidden-model stand-in | A target-only | B + CodeLlama-34B | C + CodeLlama-34B + Qwen2.5-Coder-32B |
|---|---|---|---|
| StarCoder2-3b | 0.586 | 0.665 | **0.670** |
| SmolLM2-1.7B | 0.551 | 0.655 | **0.675** |
| Mellum-4B | 0.589 | 0.632 | - |
| StarCoder2-7b | 0.585 | 0.595 (ref stage OOM -> target-only) | - |
References lift every target to ~0.63-0.675 and shrink the spread; target-only plateaus ~0.55-0.59.

## Compatibility
- Starter container image is private (ghcr unauthorized). Entry verified end-to-end (target LoRA + probe +
  reference LoRA + blend) on transformers 4.48.3 (oldest allowed by the starter requirements) and 5.16.
