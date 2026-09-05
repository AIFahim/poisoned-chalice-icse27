# Submission Changelog — Poisoned Chalice (ICSE 2027)

A chronological log of **every submission**: what we did, the leaderboard score, and the code that
produced it. Newest breakthroughs at the bottom. Metric: `S_final = ½(AUC-ROC + S_novelty)`.
Current best: **0.63496 (1st place)**. Teammate joining? Read `README.md` → this file → the notebook.

## Legend
- **LB** = public leaderboard score. **CV** = local validation AUC. `↑#1` = became 1st place.
- All models run on Sonic (UCD cluster); Kaggle scores our submitted CSV (it runs no model).

---

## Phase 1 — Loss-based MIA (frozen model, no training)
| # | method | LB | CV AUC | script | note |
|---|---|---|---|---|---|
| 1 | 3b Min-K%++ | 0.2765 | 0.541 | `submit_score.py` | standard MIA ≈ random |
| 2 | 3b plain loss (baseline) | 0.2830 | 0.554 | `submit_score.py` | reproduces public baseline exactly → pipeline verified |
| 3 | 3b rank blend | 0.2818 | ~0.556 | `submit_score.py` | no gain over loss |
| 4 | 15b plain loss | 0.3030 | 0.608 | `submit_score.py` | scale helps |
| 5 | 15b Min-K% | 0.3064 | 0.614 | `submit_score.py` | scale helps |
| 6 | cross-scale blend_all (15b + 15b−3b diff) | 0.3491 | 0.661 | `xscale.py` | |
| 7 | **cross-scale blend15_diff** (15b Min-K% + 15b−3b diff) | **0.3632 ↑#1** | 0.679 | `xscale.py` | best loss-based method |
| 8 | entropy-weighted blend (SERSEM logit part) | 0.3589 | 0.66 | `sersem.py` | logit weighting alone is weak |

**Negatives (not submitted / worse):** 7b & 3-scale blends, longer context (1024 tok), DeepSeek-Coder
reference (`xscale_ds.py`), verbatim extraction (`extract.py`). See `docs/RESULTS.md`.

## Phase 2 — Activation probe (frozen model + trained probe)  ⭐ breakthrough
Prompted by last year's report: SERSEM won via probes of intermediate activations.
| # | method | LB | CV AUC | script |
|---|---|---|---|---|
| 9 | **activation probe** (15b hidden states, 2,500-row train, strong-L2 LR) | **0.51733 ↑#1** | 0.738 | `act_extract.py` + `act_probe.py` |

Orthogonal to loss → lifts **both** AUC (0.738) and novelty (~0.30). Beats every loss-based attack.
Tuning that did NOT help: +scalar features (`probe_plus.py`), richer 8-layer extraction
(`act_extract2.py`+`probe2.py`), multi-size ensemble (`probe_ensemble.py`).

## Phase 3 — More training data (the dataset lever)  ⭐ breakthrough
Discovered we'd ignored `train.csv` (49,040 labeled rows); had trained the probe on only 2,500.
| # | method | LB | CV AUC | script |
|---|---|---|---|---|
| 10 | probe on 20k train.csv (GPU MLP) — pure | 0.5085 | 0.843 | `train_gpu.py` |
| 11 | 20k-probe + novelty-probe blend 65/35 | 0.5988 | — | `train_gpu.py` |
| 12 | 20k-probe + novelty-probe blend **60/40** | **0.5997 ↑#1** | — | `train_gpu.py` |
| 13 | probe on **full 49k** train.csv — pure | 0.5540 | 0.870 | `train_full.py` |
| 14 | **49k-probe + novelty blend w60** | **0.63496 ↑#1** | — | `train_full.py` |

**Key lesson — the AUC/novelty tension:** a data-rich probe has high AUC but LOW novelty (its top-1%
overlaps standard attacks), so *alone* it scores lower (0.554); **blending it with the high-novelty
probe captures both halves** → 0.635. More data lifts AUC monotonically (2.5k=0.738, 20k=0.843,
49k=0.870).

## Phase 4 — Fine-tuning the backbone (QLoRA) — IN PROGRESS
Frozen backbone maxed at 0.635. Fine-tuning adapts the backbone to the task (upside on top).
- `finetune_lora.py` — QLoRA (4-bit + LoRA, trainable `score` head) fine-tune of StarCoder2-15b as a
  membership classifier on 49k. Checkpoints + eval AUC every 500 steps. **Running.** Step-500 eval
  AUC = 0.696 (early; climbing).
- `extract_ft.py` + `train_ft_probe.py` — extract activations from the fine-tuned backbone, probe,
  and blend into our best (`sub_ftprobe_addbest*`). Testing whether the fine-tuned backbone adds to
  0.635. **Running (checkpoint-500 test).**

---

## Ensemble candidates (for later assembly)
The winning pattern is **blend high-AUC signal + high-novelty signal**. Components saved in
`models/submissions/` (and repo root `sub_*.csv`):
- **AUC drivers:** `sub_full_pure.csv` (49k frozen probe, AUC 0.870); (soon) fine-tuned-backbone probe.
- **Novelty driver:** `sub_probe_probe.csv` (2,500-row probe — high novelty).
- **Current best:** `sub_full_w60.csv` (0.635).
When the fine-tune finishes, add its probe/classifier as a 3rd component and re-tune blend weights
against the metric (novelty proxy over-estimates — trust LB for the final weight, per Phase-3 lesson).

## Saved artifacts (on the team machine, `models/` — gitignored, too large for git)
- `probe_49k_15b.pt` — the trained probe behind 0.635 (weights + scaler + config).
- `act_trainfull_15b.npy` / `act_train_15b.npy` / `act_15b.npy` — extracted activations (hours of GPU).
- `ft_checkpoint-500/` — the fine-tune's LoRA adapter (step 500).
- `submissions/` — every submission CSV.
