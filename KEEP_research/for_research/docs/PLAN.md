# Poisoned Chalice (ICSE 2027) — Research & Plan

## 1. What the task actually is

A **Membership Inference Attack (MIA)** against a fixed, public code model:
`bigcode/starcoder2-3b`. For each code sample, output a `membership_score` where
**higher = more likely the model was trained on it**. The `membership` label describes
overlap with the Stack corpora (StarCoder2's training data). Labels are for *evaluation only*;
the attack must never read them.

- **Target model:** `bigcode/starcoder2-3b` (3B params). **We do NOT train it.** We run
  inference on it.
- **Data (public on HuggingFace, no Kaggle join needed):** `Poisoned-Chalice/ICSE-2027-public`,
  five language configs — `Go`, `Java`, `Python`, `Ruby`, `Rust` — each with `train` and
  `validation` splits, columns `content` (code) and `membership` (member / non-member).
- **Baseline:** negative language-model loss (low loss => likely member). It sits at ~0.283 on
  the board; current leader ~0.362.
- **Metric:** starter reports ROC-AUC, but leaderboard values (0.28–0.36, i.e. below 0.5)
  strongly imply the official metric is the MIA-standard **TPR at a fixed low FPR** (e.g.
  TPR@1%FPR). **CONFIRM THIS ON THE OVERVIEW/RULES PAGE FIRST** — it changes how we optimize.
- **Compute:** GPU inference only. StarCoder2-3b is small; Kaggle's free T4 works, and our UCD
  (Sonic) GPUs work for heavier experiments.
- **Reward:** Community competition → **Kudos, no Kaggle medal**. Value here is research /
  ICSE / PhD alignment, not tier progress. Only 2 teams so far.

## 2. Do we train or run? (the Sonic question)

**No training. Inference only.** The whole game is: push each code sample through StarCoder2-3b
(and possibly one reference model) on a GPU, compute a score, submit the scores. There are no
weights to train and no shadow models worth training for a 3B target.

**Sonic's role (optional but useful):** it's a GPU inference engine, exactly like we used it in
the security comp. Use it to run StarCoder2-3b (and a reference model) over the ~tens of
thousands of validation samples fast, and to experiment with heavier attacks (reference-model
ratios, longer context, multiple scoring passes) without waiting on Kaggle's limited GPU quota.
Kaggle's own T4 is enough for a first submission; Sonic is for scaling experiments.

We already have the Sonic workflow from the security comp (SSH `sonic`, `srun --overlap` on a
GPU node, a venv with torch/transformers). **Directly reusable.**

## 3. What we reuse from the AI-Agent-Security competition

| Takeaway from security comp | How it reuses here |
|---|---|
| **Trust your CV, not the LB** | The `train` split HAS membership labels. Build a local scorer that computes the *exact* competition metric on train, and only submit when local CV improves. This is the single most important habit, and this comp's tiny public LB is even less trustworthy. |
| **Read the eval logic; optimize the exact metric** | Confirm the metric is TPR@low-FPR, then optimize *for that* (calibrate to maximize true positives at the specific FPR), not AUC. Many entrants will optimize AUC and lose points at the threshold that matters. |
| **Per-segment calibration** (we routed per model: gpt vs gemma) | Here, **per-language calibration**. Go/Java/Python/Ruby/Rust have very different loss distributions; score/threshold each language separately, then combine. |
| **Rebuild the scorer locally** (we rebuilt the guardrail) | Rebuild the MIA metric locally from the labeled train split so our number == the leaderboard's number. |
| **The Sonic GPU inference harness** | Same SSH + venv + `srun` setup runs StarCoder2 inference. No new infra needed. |

## 4. The attack menu (ranked by expected payoff vs cost)

All are **single-forward-pass, inference-only** unless noted. Beat the loss baseline in order:

1. **min-k% prob** (Shi et al. 2023) — average log-prob of the k% lowest-probability tokens
   instead of mean loss. Cheap (same pass as loss), reliably beats raw loss for LLM MIA. Try
   k ∈ {10, 20, 30}.
2. **min-k%++** — normalize each token's log-prob by the token's mean/variance over the vocab.
   Usually the best cheap attack. Start here alongside #1.
3. **zlib-normalized loss** (Carlini et al. 2021) — `loss / len(zlib.compress(text))`. Corrects
   for intrinsic code complexity. Nearly free, good on code.
4. **Reference-model ratio (calibrated)** — `score = loss_target - loss_reference`, where the
   reference is a model *not* trained on the same data (a different code model, or a smaller /
   general model). Removes the "this snippet is just easy" confound. Needs a second model pass;
   typically the **biggest single win** over raw loss. Highest payoff of the practical attacks.
5. **Ensemble** the best of the above (rank-average or logistic blend fit on the train split).
6. **Neighborhood/perturbation attacks** — expensive, marginal; only if time remains.

Skip full **LiRA / shadow models** — impractical for a 3B target and this data.

## 5. Step-by-step plan

**Phase 0 — setup (today)**
- [ ] Join the competition on Kaggle (accept rules) so the data API + submissions work. *(User action; the HF public dataset lets us start research before this.)*
- [ ] Confirm the exact **metric** on the Overview/Rules page (TPR@which-FPR? AUC?).
- [ ] Pull `Poisoned-Chalice/ICSE-2027-public` from HuggingFace (public, no join needed).

**Phase 1 — local harness (the CV backbone)**
- [ ] Write `src/score.py`: run StarCoder2-3b over samples, produce per-sample loss + token log-probs.
- [ ] Write `src/metric.py`: compute the official metric (TPR@FPR) on the labeled train split.
- [ ] Reproduce the loss baseline locally; confirm our local number tracks the ~0.283 baseline.

**Phase 2 — beat the baseline**
- [ ] Add min-k%, min-k%++, zlib scores (all from the same forward pass).
- [ ] Add a reference-model ratio (second model pass).
- [ ] Per-language calibration; blend on train; validate on a held-out slice of train.

**Phase 3 — scale + submit**
- [ ] Run the full validation set on GPU (Kaggle T4 or Sonic).
- [ ] Submit only what beats our local CV. Track LB-vs-CV agreement.

**Phase 4 — write-up**
- [ ] Since it's ICSE-linked, keep clean notes: methods, ablations, per-language results. That's
  the real prize here (paper/CV), medal aside.

## 6. Repo layout

```
poisoned_chalice_icse27/
  data/                 # gitignored; HF/Kaggle data lands here
  src/                  # score.py, metric.py, attacks.py
  notebooks/            # starter-kit-icse-27.ipynb (Kaggle GPU entry point)
  reference/starterkit/ # official ICSE starter repo (cloned)
  docs/PLAN.md          # this file
```
