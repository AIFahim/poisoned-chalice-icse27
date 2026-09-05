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
  2,500 held-out, leaderboard-scored). Kaggle scores our submitted CSV — **it runs no model.**
- **Submissions:** generous limit (~90+/day). Kaggle keeps your BEST. Deadline ~Dec 5, 2026.
- Kaggle URL: `poisoned-chalice-icse27`. Submit via `kaggle competitions submit -c
  poisoned-chalice-icse27 -f <csv> -m "..."` (creds at `~/.kaggle/`).

## CURRENT STATUS: 1st place, LB 0.63496
Team is **AIFahim, #1 by a wide margin** (next team 0.362).

**Winning method:**
1. Extract mean-pooled hidden states from **StarCoder2-15b** (layers 10/20/30/40 → 24,576-dim/file).
2. Train an **MLP probe** on **all 49k `train.csv`** rows (`src/train_full.py`, GPU). Val AUC 0.870.
3. **Blend** (rank-average, weight ~0.60) with the **high-novelty probe** = `sub_probe_probe.csv`
   (a probe trained on only the 2,500 validation-labeled rows — noisier, catches *different*
   members). → **LB 0.63496** = `sub_full_w60.csv`.

**Progression:** loss MIA ~0.28 → cross-scale diff 0.363 → activation probe 0.517 → +train.csv data
+ blend 0.600 → full 49k + blend **0.635**. (Full detail in CHANGELOG.md.)

## What's RUNNING right now (on Sonic)
- **QLoRA fine-tune** (`src/finetune_lora.py`, job `ftlora15`): 4-bit + LoRA fine-tune of
  StarCoder2-15b as a membership classifier on 49k. Checkpoints + eval AUC every 500 steps to
  `/scratch/25275311/ft_out/checkpoint-*`. Eval AUC trend: 0.696→0.772→0.810→0.823→0.837 (climbing,
  plateauing ~0.84). Near done (~step 2600/3065). On finish: saves final adapter to
  `/scratch/25275311/ft_adapter`, writes `~/mia/sub_finetune.csv` (classifier predictions).
- **Fine-tuned-backbone pipeline** (`src/extract_ft.py` + `src/train_ft_probe.py`): extract
  activations from the fine-tuned backbone → probe → blend into our best. Tested on early
  checkpoint-500 → LB 0.527–0.628 (below 0.635, as expected for an early ckpt).

## NEXT STEPS (what to do)
1. **When the fine-tune finishes:** submit `sub_finetune.csv` (the classifier's prediction) and a
   **blend of it with our best** (`sub_full_w60.csv`) at a few rank-weights — Kaggle keeps best.
2. **Re-run the ft pipeline on the FINAL (strongest) checkpoint:** `srun ... python
   src/extract_ft.py --adapter /scratch/25275311/ft_out/checkpoint-<last> --csv <val/train_sub> ...`
   then `src/train_ft_probe.py`. The final ckpt's probe should be ~0.88 → blend may beat 0.635.
3. **Ensemble idea:** blend {49k frozen probe (high AUC), novelty probe (high novelty), fine-tuned
   probe/classifier}. **Tune the final blend weight on the LB** — the novelty proxy over-estimates.
4. **Untried high-ceiling lever:** direct Stack-overlap lookup (The Stack is gated; needs a HF
   token with BigCode terms accepted; TB-scale infra).

## Sonic (UCD cluster) — infra
- `ssh sonic` (config alias, key `~/.ssh/id_ed25519_sonic`, login node `login4.compute`, account
  25275311). GPUs via Slurm partition `csgpu` (`srun --partition=csgpu --gres=gpu:1|2 --time=...`).
  **Per-user GPU quota ~4** (QOSMaxGRESPerUser) — don't exceed. CPU-only jobs: `srun
  --cpus-per-task=16` (no gres). Never run heavy compute on the login node.
- **venv:** `~/mia_env` (torch cu121, transformers, datasets, sklearn, peft, bitsandbytes).
- **HF cache on scratch:** `export HF_HOME=/scratch/25275311/hf` (home has a small quota; /scratch
  has 98TB). StarCoder2 3b/7b/15b are **ungated**; The Stack + StarCoder-v1 are **gated**.
- **Extracted activations (reusable, hours of GPU):** `/scratch/25275311/act_*.npy` (+ `_meta.csv`):
  `act_15b` (validation), `act_train_15b` (20k), `act_trainfull_15b` (49k). Fine-tuned:
  `ftact_val.npy`, `ftact_train.npy`.
- Watchers/long background ssh loops get killed by the harness — prefer **cluster-side detached
  chains** (nohup on Sonic) over local watchers for multi-hour waits.

## Repo
- Local: `/home/aifahim/dev/personal/poisoned_chalice_icse27`. GitHub: `AIFahim/poisoned-chalice-icse27`
  (**private** — keep private, comp is live). Commit with `-c user.name=AIFahim -c
  user.email=fahimboss99@gmail.com`, **no Claude co-author trailer**. Push flow: rebase on origin
  then push.
- `models/` (gitignored, on the machine): `probe_49k_15b.pt` (the 0.635 probe), the `.npy`
  activations, `ft_checkpoint-500/` (LoRA adapter), `submissions/` (all CSVs).

## Key lessons
1. Activation probing >> loss-based MIA here.
2. More training data is the biggest lever (2.5k→0.738, 20k→0.843, 49k→0.870 AUC).
3. Blend high-AUC + high-novelty (metric pays for both).
4. Trust AUC↔LB (reliable); tune the final blend weight on the LB (novelty proxy over-estimates).
5. Membership = training influence, not verbatim regurgitation (extraction attack was random).
