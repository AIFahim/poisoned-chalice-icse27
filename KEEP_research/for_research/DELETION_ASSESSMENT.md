# Deletion assessment - what `TO_DELETE/` contains and why it is safe to delete

Prepared 2026-11-28 for the move to a new PC without access to Sonic. Re-checked three times; this file
records the checks, the per-item verdicts and exactly what is given up.

## 1. What "safe" means here

`TO_DELETE/` (384 GB, 1,420 files, listed with sizes in `TO_DELETE/MOVED_FILES.txt`) may be deleted only if
nothing in it is needed for any of these:

1. running the Stage-2 package (`final_package/`), including fixing it if the organisers report a problem
   during the evaluation (Dec 3-14);
2. the fallback solution (`final_notebook_docs/`, target-only), in case the organisers reject the helper mix;
3. the paper: every number, table and confidence interval, and re-running the scripts that produce them;
4. presenting the work, or answering reviewer questions about reported results;
5. any trained Stage-2 weight that could not be rebuilt without a GPU cluster.

## 2. Checks performed

| check | result |
|---|---|
| every file at the repo root (2,195, excluding `.git`) is either linked into `KEEP_research/` or moved into `TO_DELETE/` | yes, except editor settings (`.idea/`), the sync log/lock, and one PDF in `.orca/` that turned out to be the 2026 competition report, now kept as `references/poisoned_chalice_2026_competition_report.pdf` |
| the package and both solution docs load nothing from `TO_DELETE/` | yes (searched for every moved path; only documentation mentions and old Sonic job scripts refer to them) |
| the paper's analysis scripts (`s6_bootstrap`, `s6_weights`, `s6_target_swap`, `s3_components`, `s4_mixsub`, `s4_blend`, `s2x_blend`) read only kept files | yes: `models/s2r/x/*_val.npy`, `scores_attacks_full.csv`, `data/*.csv` |
| every CSV cited in `icse27_draft/experiments.md` has a kept copy | 59 of 59, in `icse27_draft/experiments/E*/` |
| `s2r_refadapters/` duplicates the shipped adapters | all 340 (cl34) and 452 (qw32) tensors identical to `final_package/alienx_s2pkg/adapters/`; the qw14 / ds33 / ds67 originals likewise identical and kept in `models/s2r/x/` |
| `models/ft2/` duplicates `ft2_out/` | same recursive file list, sizes and byte totals (21,388,433,882 bytes); final adapter byte-identical |
| package integrity after the moves | all 61 data files present; `sha256sum -c SHA256SUMS` passed after `KEEP_research` was built |
| small score / statistics arrays separated from bulky features | every `.npy` under 60 MB in `s2r/` (32 files) and `s3ref/` (20 files) is kept; only hidden-state feature matrices are in `TO_DELETE/` |
| re-download risk | Sonic sync cron disabled (crontab line commented out) and a leftover one-shot sync job stopped before the move |

Note: the 20 small `s3ref` files exist in both folders (same files, hard-linked). Deleting `TO_DELETE/`
removes only that second name; the data stays in `KEEP_research/models/s3ref/`.

## 3. Per-item verdict

| item in `TO_DELETE/` | size | used for | needed for 1-5? | what is lost | recoverable? |
|---|---|---|---|---|---|
| `models_partB/full4b_out/`, `full4b_model/` | 148 GB | E35: Qwen3.5-4B full fine-tune, Stage-1 blend component (LB 0.563 alone) | no | Stage-1 checkpoints with optimizer state | retrain (GPU) |
| `models_partB/qwl2048_out/`, `qwl2048_adapter/` | 44 GB | E33: Qwen-32B fine-tune at 2,048 tokens, Stage-1 | no; the Stage-2 qw32 helper is a different adapter (in the package) | Stage-1 checkpoints | retrain (80 GB GPU) |
| `models/qwft/` | 44 GB | E32: Qwen-32B QLoRA fine-tune, Stage-1 | no | as above | as above |
| `models_partB/ft_out/`, `ft2_out/`, `ft3_out/`, `ft*_adapter/`, `models/ft/`, `models/ft2/`, `models/ft_checkpoint-500/` | 69 GB | E15, E26, E27: StarCoder2-15b fine-tunes, Stage-1 (trained with the revealed validation rows as eval set) | no | Stage-1 checkpoints | retrain |
| `models_partB/*act*.npy`, `qwctx_*` (64 files) | 34 GB | E10-E33: Stage-1 activation features for probes | no | features | recompute with the Stage-1 scripts |
| `models/probe_*.pt`, `ftprobe2.pt`, `qw_*`, `mel_*`, `ref_train_*.csv` | 8 GB | E10-E29: Stage-1 probes and features | no | Stage-1 probes | retrain (minutes on GPU, from features) |
| `models_partB/s3ref/` (hidden-state pools) | 17 GB | E55, E56: rejected calibrated attack (S 0.389) | no; its scalar files and logs are kept | feature pools | recompute from public models |
| `models_partB/s2r_features/` (32 files) | 22 GB | E38, E39, E53, E61: frozen stand-in target features | no; the probe scores are kept (`p_*_val.npy`) | features | `src/s2_extract.py`, ~1 h per model on one GPU |
| `models_partB/s2r_refadapters/` | 2 GB | cl34 / qw32 adapters as trained | no: exact duplicates of the package adapters | nothing | - |
| `repo_root_stage1_csvs/` (730) | 0.3 GB | Stage-1 leaderboard submission files | no: scores in the Kaggle history (E00), cited files kept | uncited Stage-1 submission files | - |
| `alienx_stage2_docs_2026-11-27.zip` | 0.04 GB | zip of the docs | no: the folders are kept and on Google Drive | nothing | - |
| `models_partB/qw38_out/`, `qwl1024_out/` | 0 | empty | no | nothing | - |

## 4. What deleting gives up

- The Stage-1 models themselves (fine-tuned StarCoder2-15b / Qwen-32B / Qwen3.5-4B and their probes). Stage 1
  is over; these models are not used by any submission and their approach does not satisfy Rule 5.d. The paper
  reports them only as history, with numbers that are recorded.
- Hidden-state feature files. Re-running a feature-level experiment would first recompute them (GPU time).

Everything the final solution, the fallback solution and the paper are built on is kept, including all 49
Stage-2 LoRA judges (`models/s2r/x/*.pt`), the run states (`models/s2r/ckpt/`) and the distillation data.

Not covered by any check: needs nobody has foreseen (for example, a decision to revisit Stage-1 models in a
later paper). If that matters, keep `models/qwft/` (44 GB, the strongest Stage-1 model) as the one exception.

## 5. No duplicates left at the repo root (2026-11-28)

`KEEP_research/` was first built with hard links. On request, the second names at the repo root were then
removed, so every kept file now exists only inside `KEEP_research/` (a move, no data removed): 2,315 root
names whose data was verified (same inode, at least two links) to be in `KEEP_research/`, then 332 empty
folders. The root `.git` (identical to `KEEP_research/.git`, `diff -r` empty) and the sync log/lock were moved
into `TO_DELETE/`. The repo root now contains only `KEEP_research/`, `TO_DELETE/` and `.idea/` (editor
settings). `KEEP_research/` is the git repository; `git status` there shows the Stage-1 CSVs moved to
`TO_DELETE/` as deleted, which is expected.
