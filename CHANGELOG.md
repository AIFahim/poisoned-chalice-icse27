# Submission Changelog — Poisoned Chalice (ICSE 2027)

A chronological log of **every submission**: what we did, the leaderboard score, and the code that
produced it. Newest breakthroughs at the bottom. Metric: `S_final = ½(AUC-ROC + S_novelty)`.
Current best: **0.70918 (1st place)**. Teammate joining? Read `README.md` → this file → the notebook.

## Legend
- **LB** = public leaderboard score. **CV** = local validation AUC. `↑#1` = became 1st place.
- All models run on Sonic (UCD cluster). Kaggle **Stage 1** scores a submitted CSV (it runs no model),
  but **Stage 2 — which produces the final ranking — re-executes your notebook** against an
  undisclosed model. See Phase 6.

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

## Phase 4 — Fine-tuning the backbone (QLoRA) — DONE
`finetune_lora.py`: 4-bit + LoRA fine-tune of StarCoder2-15b as a membership classifier on 49k,
1 epoch (3,065 steps). Eval AUC by step: 500=0.6955, 1000=0.7719, 1500=0.8098, 2000=0.8232,
2500=0.8374, 3000=0.8409, **3065=0.8410** (plateaued; 3000→3065 gained 0.0001).

| # | method | LB | val AUC | script |
|---|---|---|---|---|
| 15 | ft classifier alone (`sub_finetune.csv`) | 0.4971 | 0.8410 | `finetune_lora.py` |
| 16 | ft-classifier + 0.635-best, rank-blend w0.10..0.90 | peak **0.65102 ↑#1** at w0.39 | — | `blend_ft_clf.py` |

The weight curve is informative: LB rose to w0.40 (0.6480) then fell off hard (w0.70=0.5829,
w0.90=0.5242). Peak plateau w0.37–0.39 ≈ 0.650. **Opposite of the ckpt-500 test**, where more ft
weight always hurt — a strong ft component wants real weight, a weak one wants none.

## Phase 5 — ft-backbone probe + feature fusion → 0.70119  ⭐ breakthrough
Re-ran `extract_ft.py` (+ new `--start/--end` chunking) on the **full 49k** using ckpt-2500, then
`train_ft_probe2.py`. Then `train_fusion_probe.py`: concatenate FROZEN 15b activations with the
fine-tuned-backbone activations (24,576 + 24,576 = 49,152 dims) and train one MLP on all 49k.

| component | val AUC | note |
|---|---|---|
| `p49k` frozen 49k probe | 0.8698 | previous AUC driver |
| ft-probe ckpt-500 / 20k | 0.8467 | earlier attempt |
| **`ft2`** ft-backbone probe, 49k | **0.8943** | best single component |
| **`fusion`** frozen⊕ft2 concat, 49k | 0.8924 | *lower AUC but scored HIGHER on LB* |

| # | method | LB | script |
|---|---|---|---|
| 17 | ft2 + novelty blend w0.60 | **0.68402 ↑#1** | `train_ft_probe2.py` |
| 18 | fusion + novelty w0.58 | 0.68894 | `train_fusion_probe.py` |
| 19 | (ft2+fusion avg) + novelty, b0.64 | 0.69034 | `blend_local.py` |
| 20 | driver grid b0.66/m0.30 | 0.69697 | `blend_local.py` |
| 21 | refine b0.67/m0.20 | 0.69904 | `blend_local.py` |
| 22 | **b0.68 / m0.22** | **0.70119 ↑#1** | `blend_local.py` |

**Winning recipe (LB 0.70119):**
`0.68 · [0.22·rank(ft2) + 0.78·rank(fusion)] + 0.32·rank(novelty probe)`

**Lesson — val AUC mis-ranks components.** `fusion` had *lower* val AUC than `ft2` (0.8924 vs
0.8943) but beat it on the LB alone (0.6889 vs 0.6840) and ended up carrying ~78% of the driver.
Do not prune a component on val AUC; test it on the LB.

**Lesson — the local novelty proxy LEAKS.** `sub_probe_probe.csv` (the novelty probe) was trained on
the 2,500 *labeled validation rows*, i.e. exactly the rows any local proxy scores on. It reads
AUC=1.000 / novelty=1.000 there. Any local S_final for a blend containing it is inflated, and a
higher novelty weight inflates it further. **The novelty mixing weight is LB-tunable only.** This —
not "over-estimation" — is why the w60 blend read 0.9695 locally and 0.635 on the LB.

**Negatives this phase** (`ensemble_search.py`, coordinate ascent + split-half validation):
- Searched leak-free weight mixes **overfit**: fit 0.6648 / held-out 0.5802, *below* ft2 alone
  (0.6056). All 24 searched candidates scored under the then-best on the LB. Split-half caught it.
- Anti-reference penalty (explicitly pushing the top-1% away from loss/Min-K attacks): best 0.64706.
- 4th component (ckpt-500 ft-probe) added to the blend: 0.632–0.634, *hurts* — weak + correlated.
- w50/w65 bases instead of w60: 0.6418 / 0.6463, both worse.
- Negative weight on the 20k probe helped locally, not on the LB.

## Phase 6 — ⚠ Stage 2 is what ranks us, and a Mellum-4B transfer test
**Read `HANDOFF_CONTEXT.md` — this changes strategy.** Per <https://poisoned-chalice.org/task/>, the
Kaggle public LB is **Stage 1 only**. Final ranking comes from **Stage 2**: *"your selected notebook
is re-executed unmodified against the same evaluation data but a target model that was never
disclosed"* (re-execution window opens 4 Dec 2026). Same files, different model — so the *labels*
change too, since "member" means "in that model's training data".

**Transfer test (`extract_any.py` + `probe_mellum.py`), run on Sonic:**
extract JetBrains/Mellum-4b-base activations (llama arch, 30 layers, hidden 3072, vocab 98304 →
12,288-dim features) for validation + all 49k train, probe with our StarCoder2 labels.

| result | value |
|---|---|
| Mellum-4B probe val AUC | **0.8501** (StarCoder2-15b = 0.870) |
| full 54k extraction wall-clock | ~23 min (4B fp16 ≫ faster than 4-bit 15b) |
| shape-agnostic extractor on foreign arch | works unmodified |

**The membership signal is corpus-driven, not model-specific** — it survives a model-family swap for
~0.02 AUC. Caveat: this cannot separate "shared training corpus" from "member/non-member files
differ distributionally, so any code model separates them". Both readings are good for transfer.

---

---

## Phase 7 — weighted multi-model ensemble → 0.70918  ⭐
Three experiments, each a null *alone*, that only worked in combination.

| exp | what | val AUC | TPR@1%FPR | LB alone |
|---|---|---|---|---|
| A `exp_valtrain.py` | probe trained on train.csv **+ the 2,500 labeled val rows** | 0.8842 | 0.2724 | 0.70146 |
| B `exp_seeds.py` | 5-seed ensemble of the ft2 probe | **0.8996** | 0.3224 | 0.70111 |
| C `exp_xmodel.py` | 15b ⊕ Mellum **feature** fusion | 0.8818 | 0.2220 | — |
| — Qwen2.5-Coder-32B probe (`probe_qwen.py`) | 4-bit, 64 layers → 20,480-dim | 0.8935 | 0.2351 | — |

**A caught our own bad baseline:** ft2's TPR@1%FPR of 0.3396 sits *above* the 5-seed mean of
0.3033 from the identical recipe — i.e. the number we had been benchmarking every idea against was
a lucky seed. Some earlier "failures" were closer than they looked.

**Qwen finding:** a *frozen* 32B matches our *fine-tuned* 15b on AUC (0.8935 vs 0.8943) and beats
the frozen 15b by +0.024 — scale substitutes for fine-tuning on average-case ranking. But it has
the worst TPR@1%FPR of any strong component, so it loses on the metric (proxy 0.564 vs 0.617).
**Third time AUC and TPR@1%FPR moved in opposite directions.** The bottleneck is the low-FPR
regime, not model quality.

**What actually won** (`src/ens_multimodel.py`): a weighted ensemble searched against a
**leak-free** local proxy ½(AUC + TPR@1%FPR), split-half validated (fit-half 0.6611, held-out
0.6351, vs ft2 alone 0.6249).

```
ensemble = ft2 1.0 + qwen 1.0 + mellum 0.5 + seeds5 0.3 + fusion 0.1     (rank-averaged)
final    = 0.64 * [ 0.65*rank(ensemble) + 0.35*rank(valtrain) ] + 0.36 * rank(novelty probe)
```

| # | method | LB |
|---|---|---|
| 23 | ensemble + novelty only (no valtrain) | 0.69549 |
| 24 | + valtrain @0.25, b0.65 | **0.70489 ↑#1** |
| 25 | + valtrain @0.35, **b0.64** | **0.70918 ↑#1** |

The `b=0.64` column is cleanly unimodal in the valtrain share — 0.32→0.70724, 0.33→0.70830,
0.34→0.70901, **0.35→0.70918**, 0.36→0.70826, 0.37→0.70646 — so this is a resolved optimum, not a
lucky draw, and `b=0.64` beats 0.63 and 0.65 at every `q`.

**Lessons.**
1. **Correlation predicts duplication, not usefulness.** Qwen was rejected on r=0.845 with the
   driver (worse than Mellum's 0.814, which lost) yet earns weight 1.0 once the whole mix is
   re-optimised. Judge a component inside a *re-fitted* ensemble, not against a fixed driver.
2. **A component can be a null alone and decisive in a mix.** A and B were both level with baseline
   solo; together at ~15% each they gave 0.70119→0.70456, and valtrain at 0.35 carried 0.70918.
3. **Wait for pending submissions.** Twice the winner was the last to score (`ab_b68`, then
   `em_v25_b65`); concluding at "9 of 12" would have recorded both as nulls.
4. **A third leak, same shape as the first.** `valtrain` trains on the labeled val rows *by design*,
   so it reads AUC 0.9729 there; the first ensemble search put weight 1.0 on it and was garbage.
   Any component touching those rows (`nov`, `valtrain`) is LB-tunable only. `ens_multimodel.py`
   now documents and excludes both.

---

## Ensemble candidates (for later assembly)
The winning pattern is **blend high-AUC signal + high-novelty signal**. Components saved in
`models/submissions/` (and repo root `sub_*.csv`):
- **AUC drivers:** `sub_ft2_pure.csv` (0.8943), `sub_fus_pure.csv` (0.8924), `sub_full_pure.csv` (0.870).
- **Novelty driver:** `sub_probe_probe.csv` (2,500-row probe — high novelty, and **locally leaky**).
- **Current best:** `sub_k_q35_b64.csv` (0.70918) — see Phase 7 for the exact recipe.
The novelty half is now the untouched lever: 32% of the winning blend is still a probe trained on
2,500 rows at AUC 0.738, and every gain in Phases 4–5 came from the AUC half.

## Saved artifacts (on the team machine, `models/` — gitignored, too large for git)
- `probe_49k_15b.pt` — the trained probe behind 0.635 (weights + scaler + config).
- `act_trainfull_15b.npy` / `act_train_15b.npy` / `act_15b.npy` — extracted activations (hours of GPU).
- `ft_checkpoint-500/` — the fine-tune's LoRA adapter (step 500).
- `ft/checkpoint-{2500,3000,3065}/` — full checkpoints (adapter+optimizer, resumable) + `ft/ft_adapter/`
  (final, = 3065's weights by md5). Steps 1000/1500/2000 were rotated away by `save_total_limit=3`;
  their eval AUCs survive in each `trainer_state.json`.
- On Sonic `/scratch/25275311/`: `ftprobe2.pt` (0.8943), `probe_fusion.pt` (0.8924),
  `probe_mellum.pt` (0.8501), `ftact2_*.npy`, `mel_*.npy`.
- `submissions/` — every submission CSV.
- **Not saved anywhere:** the high-novelty probe's weights (only its predictions CSV exists), despite
  being a component of every top submission. Retrainable from `act_15b.npy` + the 2,500 val labels.
