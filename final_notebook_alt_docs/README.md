# AlienX - Stage 2 alternative solution (S 0.747)

Team AlienX, Poisoned Chalice (ICSE 2027 competition track). Status as of 2026-11-09.

## The submission

Notebook: `stage2_submission.ipynb` (this folder; the same notebook is the submission in the repo root). A LoRA classifier trained on the target model at run time,
fused with five helper code models whose adapters were trained beforehand on train.csv.

| | |
|---|---|
| Honest score, 2,500 revealed validation rows | **S 0.7467**, AUC 0.953, TPR@1%FPR 0.544 |
| Full end-to-end rehearsal (fresh target trained in the run) | S 0.7314, AUC 0.9524 |
| Runs on the organisers' job (1x A100 80GB, 128 GB RAM, 200 GB, 24 h) | yes: about 4.5 h, peak GPU 37-65 GB, RAM 12 GB |
| Package | 121 GB (5 trimmed helper models + adapters), sent as a download link |

Details: [MAIN_SOLUTION.md](MAIN_SOLUTION.md). Every number: [SCORES.md](SCORES.md). Paper log: [EXPERIMENTS.md](EXPERIMENTS.md).
Organiser answers: [RULES.md](RULES.md).

## Metric

S = 1/2 (AUC + novelty). Novelty is TPR at 1% FPR where each caught member is weighted by (1 - k/4), k = how
many of the 4 reference attacks (loss, Min-K 20%, Min-K++ 20%, zlib on StarCoder2-3b) already flag it.

"Honest" in these docs: no component was ever trained on the validation rows it is scored on. The public
leaderboard scores all 5,000 validation rows, 2,500 of which have revealed labels, so leaderboard numbers of
anything trained on those labels are inflated (labels copied + 0.5 elsewhere already scores 0.682).

## Layout

```
final_notebook_alt_docs/
  stage2_submission.ipynb  the notebook (built by kaggle/build_s2x_nb.py from src/s2x_stage2.py)
  README.md                this file
  MAIN_SOLUTION.md         design, package, rehearsal, how to run
  SCORES.md                every measured score: Stage 1, components, mixes, tuning, bias checks
  EXPERIMENTS.md           paper log: every adapter's training settings and score, ablations, history
  RULES.md                 organiser answers relevant to Stage 2
```
