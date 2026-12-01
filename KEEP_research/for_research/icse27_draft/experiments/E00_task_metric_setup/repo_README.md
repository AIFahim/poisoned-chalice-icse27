# Poisoned Chalice (ICSE 2027) - Membership Inference on StarCoder2

**1st place, public LB 0.51733.** Membership Inference Attack against `bigcode/starcoder2-3b`:
score each code file by how likely the model was trained on it (member = in The Stack).

## Winning method
A **linear probe on StarCoder2-15b intermediate activations** (mean-pooled hidden states ->
strong-L2 logistic regression, 5-fold OOF AUC 0.738). Beats every loss-based attack because
activations are orthogonal to loss (lifts both the AUC and novelty halves of `1/2(AUC+novelty)`).

## New teammate? Start here
0. **`CHANGELOG.md`** - chronological log of EVERY submission (method + score) and the current best. Start here to see the whole journey and what to ensemble.
1. **`notebooks/poisoned-chalice-solution.ipynb`** - the full tracking notebook: every method +
   code + LB score, wins and negatives, and the reproducible winning cell.
2. **`WRITEUP.md`** - narrative write-up of the approach.
3. **`docs/RESULTS.md`** - complete experiment log (every number, every negative).
4. **`docs/PLAN.md`** - research plan / attack menu.
5. **`src/`** - all runnable scripts (`submit_score.py`, `act_extract.py`, `act_probe.py`,
   `xscale.py`, `sersem.py`, ...). Submission CSVs at repo root.

## Compute
Models are run on a GPU cluster (StarCoder2-15b via device_map across 2 GPUs); the probe trains on
CPU. Kaggle does NOT run any model - we submit a CSV of `sample_id, membership_score`.

## Key findings
- Standard MIA (loss/Min-K%/zlib) is near-random here - the "Poisoned Chalice" point.
- Cross-scale memorization diff (15b vs 3b) -> LB 0.363.
- **Activation probe -> LB 0.517 (winner).**
- Membership = training influence, not verbatim regurgitation.
