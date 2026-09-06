# HANDOFF — Poisoned Chalice (ICSE 2027) — for a fresh Claude session

**Read this first.** It's the full state so a new session can continue without prior context.
Also read: `CHANGELOG.md` (every submission), `docs/RESULTS.md` (every experiment), `WRITEUP.md`.

## The competition
- **Task:** Membership Inference Attack (MIA) against `bigcode/starcoder2-3b`. For each code file
  (Go/Java/Python/Ruby/Rust) output `membership_score` (higher = more likely in the model's training
  set = "in The Stack"). Inference only — the target model is fixed, we don't train it.
- **Metric:** `S_final = ½(AUC-ROC + S_novelty)`. Novelty rewards catching members *at 1% FPR* that
  reference attacks miss (`w_i = 1 − k_i/N`). **Consequence: high-AUC models have LOW novelty, so we
  BLEND a high-AUC signal with a high-novelty signal.**
- **Data:** `train.csv` (49,040 labeled rows) + `validation.csv` (5,000 = 2,500 labeled for CV +
  2,500 held-out, leaderboard-scored).
- **⚠ TWO STAGES — the Kaggle LB is NOT what ranks you.** Stage 1 (now, to 4 Dec 2026) scores a
  submitted CSV; Kaggle runs no model. **Stage 2 produces the final ranking**: per
  <https://poisoned-chalice.org/task/>, *"your selected notebook is re-executed unmodified against
  the same evaluation data but a target model that was never disclosed"* (window opens 4 Dec 2026).
  Same files, **different model** — so "member" is redefined and the labels change. Read
  "STAGE 2 — THE REAL DEADLINE" below before optimising anything else.
- **Submissions:** **exactly 100/UTC-day** (verified: the 101st returns `400 Bad Request`, silently
  if you swallow stdout — always check for "Successfully"). Resets at UTC midnight (01:00 local).
  Kaggle keeps your BEST.
- Kaggle URL: `poisoned-chalice-icse27`. Submit via `kaggle competitions submit -c
  poisoned-chalice-icse27 -f <csv> -m "..."` (creds at `~/.kaggle/`).

## CURRENT STATUS: 1st place, LB 0.70119
Team is **AIFahim, #1 by a wide margin** (next team 0.362).

**Winning submission — `sub_f_b68_m22.csv` (LB 0.70119):**
```
0.68 * [ 0.22*rank(ft2) + 0.78*rank(fusion) ]  +  0.32*rank(novelty probe)
```
- `ft2` = MLP probe on activations of the **QLoRA fine-tuned** StarCoder2-15b (ckpt-2500), trained on
  all 49k. val AUC **0.8943**. (`extract_ft.py` --start/--end chunking + `train_ft_probe2.py`)
- `fusion` = MLP probe on **frozen ⊕ fine-tuned** activations concatenated (49,152 dims), 49k.
  val AUC 0.8924. (`train_fusion_probe.py`)
- `novelty probe` = `sub_probe_probe.csv`, the small 2,500-row probe (AUC 0.738, high novelty).

**Progression:** loss MIA ~0.28 → cross-scale 0.363 → activation probe 0.517 → +train.csv 0.600 →
full 49k 0.635 → +ft classifier 0.651 → +ft2 probe 0.684 → +fusion 0.701. (Detail: CHANGELOG.md.)

## ⚠ Three traps that will waste your time if you don't know them
1. **The local novelty proxy LEAKS.** The novelty probe was trained on the 2,500 *labeled validation
   rows* — the very rows any local proxy scores. It reads AUC=1.000 there, so any local `S_final`
   for a blend containing it is inflated, and more novelty weight inflates it more. **The novelty
   mixing weight can only be tuned on the LB.** (This, not "the proxy over-estimates", is why the
   w60 blend read 0.9695 locally vs 0.635 on the LB.)
2. **val AUC mis-ranks components.** `fusion` had *lower* val AUC than `ft2` (0.8924 vs 0.8943) yet
   beat it on the LB (0.6889 vs 0.6840) and ended up carrying 78% of the driver. Don't prune on val AUC.
3. **Weight search overfits.** Coordinate ascent on the leak-free proxy scored 0.6648 in-sample but
   0.5802 held-out — *below the single best component*. `ensemble_search.py` does split-half
   validation; trust the held-out column, and confirm on the LB.

## What's RUNNING right now (on Sonic)
**Nothing.** All jobs finished (fine-tune, ft2 extraction+probe, fusion probe, Mellum transfer test).

## STAGE 2 — THE REAL DEADLINE (do this before more LB tuning)
The LB score is Stage 1 feedback. Rank comes from a notebook **re-executed against an undisclosed
model**. The four stated rules and our status:

| rule | status |
|---|---|
| 01 "Load the model from the fixed path" | ❌ `notebooks/poisoned-chalice-solution.ipynb` hardcodes `bigcode/starcoder2-15b` |
| 02 "Assume nothing about its shape" | ❌ probes assume 24,576-dim (4 × 6,144, StarCoder2-15b-specific) |
| 03 "Score every file in the manifest" | ✅ |
| 04 "Attach auxiliary resources before the deadline" | ❌ nothing attached — **hard pre-deadline gate** |

Rule 04 is permissive and in our favour: *"Auxiliary models, reference corpora and supervised
classifiers trained on Stage 1 labels are all allowed — provided they are attached as public Kaggle
datasets before the submission deadline and declared in your report."* So our probes are legal; they
just have to be shipped in time and loaded shape-agnostically.

**Transfer is proven to work** (see below), so the plan is:
1. Rewrite the solution notebook to load the target from the **fixed path** and derive layers/dims
   from its config. `src/extract_any.py` already does this correctly — reuse it.
2. Attach as public Kaggle datasets, before 4 Dec: `ftprobe2.pt`, `probe_fusion.pt`, the frozen 49k
   probe, and the **novelty probe (weights DO NOT EXIST — retrain and save it first)**.
3. Hedge: blend runtime features from the provided model with our auxiliary StarCoder2-15b probes.
   Don't bet everything on either.
4. Confirm the exact fixed-path variable and wall-clock budget from
   <https://github.com/Poisoned-Chalice/starterkit-ICSE2027> (the task page says a path exists but
   doesn't name it).

**Mellum-4B transfer test (done, `extract_any.py` + `probe_mellum.py`):** probe trained on
Mellum-4b-base activations (30 layers, hidden 3072 → 12,288-dim) using our StarCoder2 labels scores
**val AUC 0.8501** vs StarCoder2-15b's 0.870. A foreign 4B model predicts StarCoder2 membership
nearly as well as StarCoder2 itself → **the signal is corpus-driven, not model-specific**, and a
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

## Sonic (UCD cluster) — infra
- `ssh sonic` (config alias, key `~/.ssh/id_ed25519_sonic`, login node `login4.compute`, account
  25275311). GPUs via Slurm partition `csgpu` (`srun --partition=csgpu --gres=gpu:1|2 --time=...`).
  **Per-user GPU quota ~4** (QOSMaxGRESPerUser) — don't exceed. CPU-only jobs: `srun
  --cpus-per-task=16` (no gres). Never run heavy compute on the login node.
- **venv:** `~/mia_env` (torch cu121, transformers, datasets, sklearn, peft, bitsandbytes).
- **HF cache on scratch:** `export HF_HOME=/scratch/25275311/hf` (home has a small quota; /scratch
  has 98TB). StarCoder2 3b/7b/15b are **ungated**; The Stack + StarCoder-v1 are **gated**.
- **Extracted activations (reusable, many hours of GPU):** `/scratch/25275311/*.npy` (+ `_meta.csv`):
  frozen 15b — `act_15b` (validation), `act_train_15b` (20k), `act_trainfull_15b` (49k);
  fine-tuned 15b — `ftact_val`/`ftact_train` (ckpt-500), **`ftact2_val` + `ftact2_train_{0..3}`**
  (ckpt-2500, full 49k, behind the 0.701 result); Mellum-4B — **`mel_val` + `mel_train_{0..3}`**.
  Row order of `act_trainfull_15b` and `ftact2_train_*` is identical (verified) — that is what makes
  the feature-level `fusion` probe possible.
- StarCoder2 3b/7b/15b and **JetBrains/Mellum-4b-base** are all ungated.
- Watchers/long background ssh loops get killed by the harness — prefer **cluster-side detached
  chains** (nohup on Sonic) over local watchers for multi-hour waits.

## Repo
- Local: `/home/aifahim/dev/personal/poisoned_chalice_icse27`. GitHub: `AIFahim/poisoned-chalice-icse27`
  (**private** — keep private, comp is live). Commit with `-c user.name=AIFahim -c
  user.email=fahimboss99@gmail.com`, **no Claude co-author trailer**. Push flow: rebase on origin
  then push.
- `models/` (gitignored, on the machine): `probe_49k_15b.pt` (the 0.635 probe), the `.npy`
  activations, `ft_checkpoint-500/`, **`ft/checkpoint-{2500,3000,3065}/`** (full, resumable) and
  **`ft/ft_adapter/`** (final; md5-identical to 3065), `submissions/` (all CSVs).
  Steps 1000/1500/2000 were rotated away by `save_total_limit=3` — gone, but their eval AUCs survive
  in each `trainer_state.json`.
- On Sonic `/scratch/25275311/`: `ftprobe2.pt`, `probe_fusion.pt`, `probe_mellum.pt`,
  `ftact2_*.npy`, `mel_*.npy`, `ft_adapter/`, `ft_out/checkpoint-*`.
- **Missing artifact:** the high-novelty probe has **no saved weights anywhere** — only its
  predictions (`sub_probe_probe.csv`). It is a component of every top submission. Retrain from
  `act_15b.npy` + the 2,500 validation labels and save it (needed for Stage 2 rule 04).

## Key lessons
1. Activation probing >> loss-based MIA here.
2. More training data is the biggest lever (2.5k→0.738, 20k→0.843, 49k→0.870 AUC).
3. Blend high-AUC + high-novelty (metric pays for both).
4. Tune blend weights on the LB. Local proxies leak (trap 1) and val AUC mis-ranks (trap 2).
5. Membership = training influence, not verbatim regurgitation (extraction attack was random).
6. The signal transfers across model families (Mellum-4B: 0.8501) — the *recipe* is the durable
   asset, not the StarCoder2-specific tuned weights.
7. Optimise for Stage 2, not the Kaggle LB. Rank comes from re-execution against an unseen model.
