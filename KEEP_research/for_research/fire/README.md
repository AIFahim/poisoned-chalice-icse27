# Archive: team "fire" (Kaggle user zhangchuang)

Public material from the competitor, archived 2026-10-09 after they deleted or privatised it. It was
downloaded while public, read-only, for reference. **Do not copy their methods into our Stage-2 entry
without checking them against Rule 5.d.**

## Notebooks (`notebooks/`)
- `chalice-oracle-stage2/`: model-free **label lookup**. It hashes each file into The Heap's
  `exact_duplicates_stackv2` column. **Banned by Rule 5.d** (organisers' update, 2026-10-01).
- `chalice-oracle-stage2-xz-full-coverage-lookup/`: the same lookup, with a min-k NLL fallback.
  **Banned.**

## Datasets (`datasets/`)
| dataset | what we have | notes |
|---|---|---|
| pc27-aux-backbones | README and the 4 provenance scripts (`legit_stage2_v4.py` etc.) | The 14 GB weights (StarCoder2-7b, Qwen2.5-Coder-3B) were not downloaded; both are public upstream models. Their "target-only" recipe: 30 layer/pool views -> PCA-1024 -> per-language logistic regression, transductive on train + revealed val, whitened-kNN aux. Its default `PC_NO_INJECT=0` **copies the revealed validation labels into the submission**. |
| pc27-aux-signals | all files | Precomputed rank signals for the Stage-1 validation rows from SC2-7b / Qwen / DeepSeek / stable-code / SC2-3b. They are tied to these exact files and are useless for Stage 2's new files. |
| pc27-ref-attack-scores | all files | Their prior submission CSVs, used to rebuild novelty weights. |
| poisoned-chalice-mia-probe | all files | A GBM probe on 30 scalar features (their LB 0.33). |
| sersem-stage2-assets | both scripts | SERSEM weight mask + train/eval. |
| pc27-official-data | README only | A re-host of the official train/validation CSVs, identical to our `data/`. |

## Not archived
- **Lookup tables** (`heap-stackv2-flag-map`, `chalice-heap-stackv2-flags`, `pc27-heap-flag-map`,
  `heap-stackv2-membership-index`). They are banned under Rule 5.d, we never downloaded them, and they
  are now private.

## Context
- **2026-10-09:** fire reached public LB **1.00000**. A perfect score over all 5,000 rows, including the
  2,500 hidden labels, is not reachable by any model. It implies the banned Heap lookup.
- The public LB scores all 5,000 validation rows, including the revealed half: copying the revealed
  labels alone scores 0.682. See `poison-chalice-samia/RESULTS.md`.
