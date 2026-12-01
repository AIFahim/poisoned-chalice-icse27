# AlienX - Stage 2 target-only solution (work in progress)

Team AlienX, Poisoned Chalice (ICSE 2027 competition track). Status 2026-11-18.

Only the organisers' target model scores the files: several judges built from that one model (LoRA classifiers
fine-tuned on train.csv, with and without offline distillation labels, plus a hidden-state probe), averaged.
The organiser approved fine-tuning the target and probing its hidden states (2026-11 answer, RULES.md).

| | |
|---|---|
| Best honest score, StarCoder2-3b, revealed rows | **S 0.6631** (AUC 0.918) |
| Kaggle leaderboard, same ensemble, no labels used | **0.63368** |
| Kaggle leaderboard, same ensemble + revealed labels pasted in | 0.85010 |
| Kaggle leaderboard, without distillation | 0.62421 |
| Goal | 0.75 - not reached yet |

The single Stage-2 notebook is still to be built (MAIN_SOLUTION.md section 6). The 0.747 solution (helper
models + target) is in `final_notebook_alt_docs/`; the repo-root `stage2_submission.ipynb` is that one.

## Files

```
final_notebook_docs/
  README.md          this file
  MAIN_SOLUTION.md   the target-only solution explained, scores, Kaggle results, next steps
  SCORES.md          every experiment of the target-only campaign
  RULES.md           organiser answers and how this solution relates
```
