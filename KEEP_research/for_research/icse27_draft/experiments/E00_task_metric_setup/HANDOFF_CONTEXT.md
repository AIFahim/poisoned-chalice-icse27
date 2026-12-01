# HANDOFF - Poisoned Chalice (ICSE 2027) - for a fresh Claude session

**Read this first.** It's the full state so a new session can continue without prior context.
Also read: `CHANGELOG.md` (every submission), `docs/RESULTS.md` (every experiment), `WRITEUP.md`.

## The competition
- **Task:** Membership Inference Attack (MIA) against `bigcode/starcoder2-3b`. For each code file
  (Go/Java/Python/Ruby/Rust) output `membership_score` (higher = more likely in the model's training
  set = "in The Stack"). Inference only - the target model is fixed, we don't train it.
- **Metric:** `S_final = 1/2(AUC-ROC + S_novelty)`. Novelty rewards catching members *at 1% FPR* that
  reference attacks miss (`w_i = 1 - k_i/N`). **Consequence: high-AUC models have LOW novelty, so we
  BLEND a high-AUC signal with a high-novelty signal.**
- **Data:** `train.csv` (49,040 labeled rows) + `validation.csv` (5,000 = 2,500 labeled for CV +
  2,500 held-out, leaderboard-scored).
- **[warn] TWO STAGES - the Kaggle LB is NOT what ranks you.** Stage 1 (now, to 4 Dec 2026) scores a
  submitted CSV; Kaggle runs no model. **Stage 2 produces the final ranking**: per
  <https://poisoned-chalice.org/task/>, *"your selected notebook is re-executed unmodified against
  the same evaluation data but a target model that was never disclosed"* (window opens 4 Dec 2026).
  Same files, **different model** - so "member" is redefined and the labels change. Read
  "STAGE 2 - THE REAL DEADLINE" below before optimising anything else.
- **Submissions:** **exactly 100/UTC-day** (verified: the 101st returns `400 Bad Request`, silently
  if you swallow stdout - always check for "Successfully"). Resets at UTC midnight (01:00 local).
  Kaggle keeps your BEST.
- Kaggle URL: `poisoned-chalice-icse27`. Submit via `kaggle competitions submit -c
  poisoned-chalice-icse27 -f <csv> -m "..."` (creds at `~/.kaggle/`).

## CURRENT STATUS: 1st place, LB 0.73741
Team **AIFahim_UCD_LERO**. 2nd place 0.50316 ("Make LLM Great Again", climbing: 0.434 -> 0.503).

**Winning submission - `sub_y1_s35_q22.csv` (LB 0.73741):**
```
ens   = rank-avg( ft3*1.0 + sel*0.35 + qwen*1.0 + mellum*0.5 + seeds5*0.3 + fusion*0.1 )
final = 0.66 * [ 0.78*ens + 0.22*rank(valtrain) ] + 0.34 * rank(novelty probe)
```
- `ft3` = probe on the RETRAINED QLoRA backbone (rank 64 + MLP targets, ckpt-3000). val AUC 0.9094.
  Built by `run_ft3.sh` -> `train_ft3_probe.py`. **This swap alone was +0.023 LB.**
- `sel` = selective pooling `mean+mink20` over 2048 tokens (val AUC 0.9120, TPR@1% 0.3339) -
  `extract_select.py` -> `ablate_select.py`. Pools over the lowest-confidence 20% of tokens.
- `qwen`/`mellum`/`seeds5`/`fusion`/`valtrain`/`novelty probe` as in Phase 7.

Both knobs are bracketed on both sides: q=0.22 (0.20->.73712, 0.22->.73741, 0.25->.73620) and
b=0.66. Sel weight is flat 0.10-0.35. **Further weight tuning is noise-fitting.**

**Progression:** 0.283 loss-MIA -> 0.363 cross-scale -> 0.517 probe -> 0.600 +train.csv -> 0.635 full
49k -> 0.651 +ft classifier -> 0.684 +ft2 -> 0.701 +fusion -> 0.709 +multi-model -> 0.734 +ft3 backbone
-> **0.737 +selective pooling**.

**Report with charts:** `docs/submission_report.html` (self-contained; 200 submissions grouped by
the decision each tested, CV-vs-LB scatter, what worked / what didn't with diagnoses).

## [warn] Traps that will waste your time if you don't know them
1. **The local novelty proxy LEAKS.** The novelty probe was trained on the 2,500 *labeled validation
   rows* - the very rows any local proxy scores. It reads AUC=1.000 there, so any local `S_final`
   for a blend containing it is inflated, and more novelty weight inflates it more. **The novelty
   mixing weight can only be tuned on the LB.** (This, not "the proxy over-estimates", is why the
   w60 blend read 0.9695 locally vs 0.635 on the LB.)
2. **val AUC mis-ranks components.** `fusion` had *lower* val AUC than `ft2` (0.8924 vs 0.8943) yet
   beat it on the LB (0.6889 vs 0.6840) and ended up carrying 78% of the driver. Don't prune on val AUC.
3. **Weight search overfits.** Coordinate ascent on the leak-free proxy scored 0.6648 in-sample but
   0.5802 held-out - *below the single best component*. `ensemble_search.py` and
   `ens_multimodel.py` do split-half validation; trust the held-out column, confirm on the LB.
4. **`valtrain` leaks too.** It trains on the 2,500 labeled val rows *by design* and reads AUC
   0.9729 on them. Both it and `nov` are legitimate submission components but must be EXCLUDED
   from any local scoring; their weights are LB-tunable only.
5. **ALWAYS wait for pending submissions before concluding.** Twice the winning candidate was the
   last to score (`ab_b68` 0.70352, `em_v25_b65` 0.70489); calling it at "9 of 12" recorded both
   as nulls.
6. **Correlation predicts duplication, not usefulness.** Qwen-32B was rejected on r=0.845 with the
   driver, then earned weight 1.0 once the whole ensemble was re-fitted. Judge a component inside
   a *re-optimised* mix, not against a frozen driver.
7. **AUC and TPR@1%FPR keep moving in opposite directions** (rich features, Qwen, xmodel fusion).
   S_novelty ~ TPR@1%FPR here, so AUC gains alone have not moved the LB since 0.70456. The
   bottleneck is the low-FPR regime, not model quality.
8. **TPR@1%FPR has a ~0.05 seed-to-seed swing.** Two runs of the IDENTICAL recipe gave 0.2629 and
   0.3118. Single-run TPR differences below ~0.05 are not evidence of anything.
9. **The local proxy does not predict LB for driver selection.** `ft3` had the WORST proxy of the
   fine-tuned probes (0.5861 vs ft2's 0.6141) and produced the biggest LB gain (+0.023).
10. **Top-k post-processing is a dead family.** The AUC-optimal and novelty-heavy rankings select an
   IDENTICAL top 1% (50/50 overlap), so region-specific weights / threshold tricks are all no-ops.

## What's RUNNING right now (12 Sep)
- **`qwft`** (`src/finetune_qwen.py`): QLoRA fine-tune of **Qwen2.5-Coder-32B** (rank 64, attn+MLP
  `gate/up/down_proj`, 1 epoch, ~17h, checkpoints every 500 steps, none discarded). Queued - the
  cluster was full. Rationale: fine-tuning beat size on the 15b, but frozen Qwen-32B (0.8935) also
  beat the frozen 15b (0.8698) despite not sharing training data with the target, so scale
  overcame the corpus advantage. Fine-tuning a 32B is the untested combination of both, and it is
  the only lever that ever produced step changes. Risk: may OOM (18GB in 4-bit + ~500M adapter
  params + optimiser on a 48GB card) - if so, drop to rank 32 or attention-only targets.

## STAGE 2 - THE REAL DEADLINE (do this before more LB tuning)
The LB score is Stage 1 feedback. Rank comes from a notebook **re-executed against an undisclosed
model**. The four stated rules and our status:

**DONE - the entry exists: `notebooks/stage2-submission.ipynb`.**

| rule | status |
|---|---|
| 01 "Load the model from the fixed path" | [done] `resolve_model_path()` discovers the attached model (env vars, then any Kaggle input dir with a `config.json`); the Stage 1 id is only a dev fallback |
| 02 "Assume nothing about its shape" | [done] depths are fractions of `num_hidden_layers`, width follows `hidden_size`; proven unmodified on starcoder2 (40x6144), Mellum/llama (30x3072), Qwen2 (64x5120) |
| 03 "Score every file in the manifest" | [done] asserted finite + complete, 5000/5000 |
| 04 "Attach auxiliary resources before the deadline" | [done] **not needed** - probes train at runtime, so the 4 Dec public-dataset gate is gone |

Validated end-to-end on Sonic at full scale (49k+5k): **rich probe holdout AUC 0.8489** with the
3b fallback (frozen 15b reference 0.8698), all cells executed via `src/run_notebook.py`.
Pushed **private** to Kaggle as `aifahim/poisoned-chalice-stage-2` (id is HYPHENATED - pushing
`...stage2` creates a second kernel). v1 failed with `CUDA error: no kernel image is available for
execution on the device` (Kaggle GPU arch vs its torch build; log in `docs/kaggle_stage2_run1.log`).
v2 adds `gpu_sanity()` - a tiny matmul that picks a workable device/dtype and degrades
fp16->fp32->CPU instead of crashing mid-featurisation.

**Accepted trade:** Stage 2 runs the frozen-probe + blend recipe, NOT our fine-tuned 0.709 one,
because (a) the tuned probes are dimension-locked to StarCoder2-15b and (b) rule 04 requires
*public* attachment and the user has said never to disclose publicly while the competition is live.

Rule 04 is permissive and in our favour: *"Auxiliary models, reference corpora and supervised
classifiers trained on Stage 1 labels are all allowed - provided they are attached as public Kaggle
datasets before the submission deadline and declared in your report."* So our probes are legal; they
just have to be shipped in time and loaded shape-agnostically.

**Transfer is proven to work** (see below), so the plan is:
1. Rewrite the solution notebook to load the target from the **fixed path** and derive layers/dims
   from its config. `src/extract_any.py` already does this correctly - reuse it.
2. Attach as public Kaggle datasets, before 4 Dec: `ftprobe2.pt`, `probe_fusion.pt`, the frozen 49k
   probe, and the **novelty probe (weights DO NOT EXIST - retrain and save it first)**.
3. Hedge: blend runtime features from the provided model with our auxiliary StarCoder2-15b probes.
   Don't bet everything on either.
4. Confirm the exact fixed-path variable and wall-clock budget from
   <https://github.com/Poisoned-Chalice/starterkit-ICSE2027> (the task page says a path exists but
   doesn't name it).

**Mellum-4B transfer test (done, `extract_any.py` + `probe_mellum.py`):** probe trained on
Mellum-4b-base activations (30 layers, hidden 3072 -> 12,288-dim) using our StarCoder2 labels scores
**val AUC 0.8501** vs StarCoder2-15b's 0.870. A foreign 4B model predicts StarCoder2 membership
nearly as well as StarCoder2 itself -> **the signal is corpus-driven, not model-specific**, and a
model swap costs only ~0.02 AUC. Full 54k extraction took **~23 min** on a 4B model, so the pipeline
fits a notebook budget. Caveat: this can't separate "shared corpus" from "members/non-members differ
distributionally"; both readings are fine for transfer.

## OTHER NEXT STEPS
1. **The novelty half is the untouched lever.** 32% of the winning blend is still a 2,500-row probe
   at AUC 0.738; every gain in this session came from the AUC half. Build a *better* high-novelty
   component (e.g. probes explicitly decorrelated from the reference attacks) rather than relying on
   a small-sample probe being incidentally different.
2. **Stop micro-tuning blend weights.** The top of the surface spans ~0.008 across a wide region,
   comparable to LB noise; further tuning fits the public split and risks the private one.
3. **Untried high-ceiling lever:** direct Stack-overlap lookup (gated; needs HF token with BigCode
   terms accepted; TB-scale infra).

## Sonic (UCD cluster) - infra
- `ssh sonic` (config alias, key `~/.ssh/id_ed25519_sonic`, login node `login4.compute`, account
  25275311). GPUs via Slurm partition `csgpu` (`srun --partition=csgpu --gres=gpu:1|2 --time=...`).
  **Per-user GPU quota ~4** (QOSMaxGRESPerUser) - don't exceed. CPU-only jobs: `srun
  --cpus-per-task=16` (no gres). Never run heavy compute on the login node.
- **venv:** `~/mia_env` (torch cu121, transformers, datasets, sklearn, peft, bitsandbytes).
- **HF cache on scratch:** `export HF_HOME=/scratch/25275311/hf` (home has a small quota; /scratch
  has 98TB). StarCoder2 3b/7b/15b are **ungated**; The Stack + StarCoder-v1 are **gated**.
- **Extracted activations (reusable, many hours of GPU):** `/scratch/25275311/*.npy` (+ `_meta.csv`):
  frozen 15b - `act_15b` (validation), `act_train_15b` (20k), `act_trainfull_15b` (49k);
  fine-tuned 15b - `ftact_val`/`ftact_train` (ckpt-500), **`ftact2_val` + `ftact2_train_{0..3}`**
  (ckpt-2500, full 49k, behind the 0.701 result); Mellum-4B - **`mel_val` + `mel_train_{0..3}`**.
  Row order of `act_trainfull_15b` and `ftact2_train_*` is identical (verified) - that is what makes
  the feature-level `fusion` probe possible.
- StarCoder2 3b/7b/15b and **JetBrains/Mellum-4b-base** are all ungated.
- Watchers/long background ssh loops get killed by the harness - prefer **cluster-side detached
  chains** (nohup on Sonic) over local watchers for multi-hour waits.

## Repo
- Local: `/home/aifahim/dev/personal/poisoned_chalice_icse27`. GitHub: `AIFahim/poisoned-chalice-icse27`
  (**private** - keep private, comp is live). Commit with `-c user.name=AIFahim -c
  user.email=fahimboss99@gmail.com`, **no Claude co-author trailer**. Push flow: rebase on origin
  then push.
- `models/` (gitignored, on the machine): `probe_49k_15b.pt` (the 0.635 probe), the `.npy`
  activations, `ft_checkpoint-500/`, **`ft/checkpoint-{2500,3000,3065}/`** (full, resumable) and
  **`ft/ft_adapter/`** (final; md5-identical to 3065), `submissions/` (all CSVs).
  Steps 1000/1500/2000 were rotated away by `save_total_limit=3` - gone, but their eval AUCs survive
  in each `trainer_state.json`.
- On Sonic `/scratch/25275311/`: `ftprobe2.pt`, `probe_fusion.pt`, `probe_mellum.pt`,
  `ftact2_*.npy`, `mel_*.npy`, `ft_adapter/`, `ft_out/checkpoint-*`.
- **Missing artifact:** the high-novelty probe has **no saved weights anywhere** - only its
  predictions (`sub_probe_probe.csv`). It is a component of every top submission. Retrain from
  `act_15b.npy` + the 2,500 validation labels and save it (needed for Stage 2 rule 04).

## Key lessons
1. Activation probing >> loss-based MIA here.
2. More training data is the biggest lever (2.5k->0.738, 20k->0.843, 49k->0.870 AUC).
3. Blend high-AUC + high-novelty (metric pays for both).
4. Tune blend weights on the LB. Local proxies leak (trap 1) and val AUC mis-ranks (trap 2).
5. Membership = training influence, not verbatim regurgitation (extraction attack was random).
6. The signal transfers across model families (Mellum-4B: 0.8501) - the *recipe* is the durable
   asset, not the StarCoder2-specific tuned weights.
7. Optimise for Stage 2, not the Kaggle LB. Rank comes from re-execution against an unseen model.
