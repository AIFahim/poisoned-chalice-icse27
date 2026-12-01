# Analysis artifacts

Machine-readable data behind `docs/submission_report.html`. Regenerate with:

```bash
kaggle competitions submissions -c poisoned-chalice-icse27 -v --page-size 200 > subs.csv
python3 src/export_analysis.py subs.csv     # writes this directory
python3 src/make_report.py                  # writes docs/submission_report.html
```

| file | contents |
|---|---|
| `submissions.csv` | every scored submission in the API window (Sep 7-12), labelled with the **decision it tested** |
| `components_cv.csv` | each component's val-labelled AUC and TPR@1%FPR, plus the best LB reached with it as driver |
| `weight_sweeps.csv` | blend knobs mined from submission filenames: `q` (valtrain share), `b` (driver vs novelty), `s` (sel weight), with n / best / mean LB per value |
| `group_summary.csv` | per-experiment-family n, best, median, worst |

## Reading these safely

**The Kaggle API caps at 200 rows**, so `submissions.csv` starts at 0.70-era submissions
(Sep 7). The earlier 0.283 -> 0.635 phase is documented in `CHANGELOG.md` Phases 1-4.

**CV values are single-run measurements.** TPR@1%FPR has a ~0.05 seed-to-seed swing - two runs of
the identical recipe gave 0.2629 and 0.3118. Differences below ~0.05 in that column are not
evidence. AUC is far more stable.

**`mean_lb` in `weight_sweeps.csv` is confounded** by which ensemble each submission used: a knob
value tested only in the later, stronger ensembles will look better than one tested early. Compare
values *within* a single experiment family (same filename prefix), not across the whole file.

**Two components leak locally** and are excluded from every local score: the novelty probe and
`valtrain` are both trained on the 2,500 labelled validation rows, so they read AUC ~1.000 there.
Their blend weights are LB-tunable only.

## The two findings that most constrain future work

1. **CV does not predict LB for driver selection.** `ft3` had the *worst* local proxy of the
   fine-tuned probes (0.5861 vs ft2's 0.6141) and produced the largest LB gain (+0.023).
2. **The AUC-optimal and novelty-heavy rankings select an identical top 1%** (50/50 overlap).
   Since TPR@1%FPR is decided entirely in that slice, region-specific weights and top-k
   post-processing tricks are all no-ops - verified, not assumed.
