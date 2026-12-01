# KEEP_research - everything needed for the paper, the presentation and the Stage-2 package

> Layout since 2026-11-30: `KEEP_research/final_package/` (the Stage-2 submission) and `KEEP_research/for_research/` (everything else, including this file and the git repository). Paths below are relative to `for_research/`, except `final_package/`, which now sits next to it.

Built 2026-11-28 with hard links: it takes no extra disk space, and the data stays on disk as long as either
this folder or the original repo path still points to it. Deleting `../TO_DELETE/` never touches anything
here. Full file list with sizes: `KEEP_FILES.txt` (2,159 files). `.git` is a real copy (9 MB), so this folder
is a complete repository on its own.

## 1. Stage-2 submission (send to the organisers)

| path | what |
|---|---|
| `final_package/` | the reproduction package, 121 GB: `run.sh`, `stage2_submission.ipynb`, `src/` (3 files), `data/train.csv`, `alienx_s2pkg/` (5 trimmed helper models + 5 adapters), `SHA256SUMS` (61 files, verified 2026-11-28), `README.md` (how to run) |
| `final_notebook_alt_docs/` | documentation of this solution (MAIN_SOLUTION, SCORES, RULES, EXPERIMENTS, README) + the notebook |
| `stage2_submission.ipynb` | same notebook as in the package |

## 2. Paper and presentation

| path | what |
|---|---|
| `icse27_draft/paper/` | `main.tex`, `refs.bib`, `main.pdf`, README |
| `icse27_draft/experiments.md` + `icse27_draft/experiments/E00..E70/` | log of all 71 experiments and, per experiment, its scripts, logs, result tables and every CSV the log cites (59 of 59 checked present) |
| `reports/`, `research_notes/` | literature review on membership inference for code models |
| `last_year_solution_paper.pdf` | SERSEM paper (format reference) |
| `docs/` | Stage-1 plan, results, Stage-2 report, submission report, analysis CSVs |
| `final_notebook_docs/` | the target-only alternative (documented in the paper's "Target-only variant") |
| `README.md`, `CHANGELOG.md`, `WRITEUP.md`, `HANDOFF_CONTEXT.md` | Stage-1 history |

## 3. Data and result files the paper's numbers are computed from

| path | used by |
|---|---|
| `data/train.csv`, `data/validation.csv` | everything (also inside the package) |
| `models/s2r/x/*_val.npy` (74 score files), `models/s2r/x/scores_attacks_full.csv`, `bias_scores.npy` | Table I, bootstrap CIs (`src/s6_bootstrap.py`), weights test (`s6_weights.py`), target swap (`s6_target_swap.py`), `s3_components.py`, `s4_mixsub.py` |
| `models/s2r/stage2_run/` | full rehearsal outputs (S 0.7314) |
| `models/s2r/*.json`, `*_meta.csv`, the 32 small `models/s2r/*.npy` (per-file loss statistics, LoRA / OOF / FSD scores of E38-E40, E53-E54) | Stage-2 rehearsal results and raw inputs of the calibrated-attack numbers |
| `models/s3ref/*_scalars.npy`, `*_meta.csv` (20 files, 14 MB) | reference-model statistics behind the E55 dependency test |
| `models/s4/teach_60000.parquet` + `teach_raw_*.npy` | distillation labels of the target-only variant |
| `models/sonic_mia_s2r/`, `models/sonic_mia_src/` | every Sonic job script and log (evidence for the run tables) |
| `models/submissions/`, `submissions/` | Stage-2 submission CSVs (honest / with labels / helpers only / target only) |
| `submission.csv`, `submission_15b*.csv` | E01/E02 leaderboard files |

## 3b. Trained Stage-2 weights (kept because they cannot be rebuilt without a GPU cluster)

| path | what | size |
|---|---|---|
| `models/s2r/x/*.pt` (49) | every Stage-2 LoRA judge: helper adapters incl. variants (cl34/qw32 are in the package; qw14, ds33, ds67 + 13 ds67 tuning variants, q35_27, sc15) and all target-model judges (t2_*, t3_* on StarCoder2-3b/7b, SmolLM2, Mellum). Needed to score any new files with the paper's judges, e.g. a reviewer request or a follow-up study; retraining costs 3.6-18 GPU-hours each | 28 GB |
| `models/s2r/ckpt/` | run states (LoRA + probes + reference adapters) of the E45/E46 Stage-2 notebook runs; lowest-value item here, drop it if space is tight | 18 GB |
| `models/s2r/fse_clean.parquet` | cleaned FSE-2026 pool the distillation subset was drawn from | 0.8 GB |

Missing, not on this PC or on Sonic: `validation_with_baseline_predictions.csv` (38.7 MB, Kaggle competition
data `poisoned-chalice-icse27`). `s6_weights.py` and `s6_target_swap.py` need it to be re-run; their outputs are
already recorded in experiments E67/E68.

## 4. Code

| path | what |
|---|---|
| `src/` | every script (Stage 1 and 2) |
| `kaggle/` | notebook builders and the Kaggle notebooks we ran (all private) |
| `scripts/` | Sonic job scripts, `sync_ckpts.sh` |
| `notebooks/`, `reference/` | starter kit and early notebooks |
| `poison-chalice-samia/` | teammate's variant notebooks and results |
| `fire/` | read-only archive of the rival team's public material (context for Rule 5.d) |

Not included (left at the repo root, not research files): `.idea/`, `.orca/` (editor settings).

## 5. Added after the final check

| path | what |
|---|---|
| `references/poisoned_chalice_2026_competition_report.pdf` | the 2026 competition report (cited as [pcreport] in the paper) |
| `DELETION_ASSESSMENT.md` | why everything in `../TO_DELETE/` can be deleted, with the checks |
