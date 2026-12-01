# PC27 Auxiliary Backbones — declared auxiliary resource (Submission Contract 04)

Competition: The Poisoned Chalice of LLM Evaluation (poisoned-chalice-icse27), team fire (teamId 16982979).

## Purpose of this dataset

Per the competition Submission Contract (rule 04, poisoned-chalice.org/task/):
"Auxiliary models, reference corpora and supervised classifiers trained on Stage 1 labels
are all allowed — provided they are attached as public Kaggle datasets before the
submission deadline and declared in your report."

This dataset attaches the auxiliary model weights used by our attack, so that a Stage 2
re-execution (no internet access) can recompute every auxiliary signal.

## Contents

- `starcoder2-7b/` — bigcode/starcoder2-7b weights (safetensors + tokenizer). Upstream: BigCode OpenRAIL-M.
- `qwen2.5-coder-3b/` — Qwen/Qwen2.5-Coder-3B weights (safetensors + tokenizer). Upstream: Apache-2.0.
- `provenance/` — the exact scripts that consume these weights
  (`legit_stage2_v4.py` feature extraction; `step2_build_variants_xbb.py` 30-view per-language
  transductive LR; `aux_sweep_xbb.py` whitened-kNN aux; `integrate_backbones_nway.py` rank ensemble).

## How the auxiliary models are used

For every evaluation file x, we run each auxiliary backbone (fixed, from this dataset) and
extract per-token hidden states at a fixed proportional layer range; pooled (mean / masked)
vectors form per-view features. Per view and per language, a logistic-regression scorer is
trained on Stage 1 released labels (the official train.csv membership labels plus the public
half of the official validation.csv membership labels — both are part of the released
Competition Data, not External Data). Final scores combine the auxiliary-backbone signals
with the target-model signal by per-language rank averaging only; no label is consulted in
the final fusion step, and no External Data (lookup tables, training-corpus matching,
metadata proxies) is consulted anywhere — Rule 5.d.

## Stage 1 results

- incumbent (target-only recipe): LB 0.77212 (ref 56874193)
- cross-backbone ensemble (this dataset + target model): LB 0.78385 (w=0.80)

## Contact

Team fire — via the competition discussion forum or poisoned-chalice.org organizer contacts.
