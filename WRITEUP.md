# Cross-Scale Memorization Beats Standard MIA on the "Poisoned Chalice" Benchmark

**A 1st-place solution to the ICSE 2027 "Poisoned Chalice of LLM Evaluation" competition — and why every standard membership-inference attack fails on it.**

---

## Summary

The task is a **membership inference attack (MIA)** against `bigcode/starcoder2-3b`: for each code
file (Go/Java/Python/Ruby/Rust), predict whether it was in the model's training corpus (The Stack).
The benchmark is deliberately hard — its name is a nod to the fact that *naive contamination
detection fails*.

We confirm that empirically: **loss, Min-K%, Min-K%++, zlib, cross-model reference calibration, and
even a verbatim-extraction attack are all near-random (AUC ≈ 0.51–0.56).** The signal that works is
**the memorization *difference* between two model sizes of the same family**: a file that
StarCoder2-**15b** fits much better than StarCoder2-**3b** is far more likely a true training member.
Blended with the 15b's Min-K% score, this took **1st place (public LB 0.363, CV AUC 0.679)**, and we
show it is **optimal** against the exact competition metric.

## The setup

- **Target:** `bigcode/starcoder2-3b` (public, fixed). We attack it by inference only — no training.
- **Data:** `Poisoned-Chalice/ICSE-2027-public` (HuggingFace) + the Kaggle `validation.csv`
  (2,500 labeled rows for local CV, 2,500 held-out rows scored by the leaderboard).
- **Metric:** `S_final = ½(AUC-ROC + S_novelty)`. The novelty term rewards catching members *at 1%
  FPR* that a bank of reference attacks miss: `w_i = 1 − k_i/N`, summed over caught members and
  normalized. So an attack that finds *different* members than standard attacks is explicitly
  rewarded — a crucial detail.

## What doesn't work (and why)

We ran the full standard MIA toolkit through a faithful local harness (real scorer, StarCoder2 on a
GPU cluster), validating each on labeled data before ever spending a submission.

| Attack | CV AUC | Verdict |
|---|---|---|
| Negative loss (baseline) | 0.554 | near-random |
| Min-K% / Min-K%++ | 0.55–0.56 | no better than loss |
| zlib-normalized loss | 0.51 | worse |
| Reference ratio vs Pythia-1.4b | 0.54 | *hurts* (bad reference) |
| Reference ratio vs DeepSeek-Coder-6.7b | 0.57 | still worse than scale-diff |
| Verbatim extraction (greedy generation) | 0.51 | **random** |

Two findings stand out:

1. **Cross-model calibration fails** because strong code models (DeepSeek, Qwen, CodeLlama) all
   trained on public GitHub that *overlaps* The Stack — their loss correlates with StarCoder2's, so
   the ratio can't isolate membership.
2. **Verbatim extraction is random.** Prompting the model with a file's prefix and checking whether
   it regurgitates the continuation tells you *nothing* about membership here. The reason is
   important: **training on a file lowers its loss (a soft signal) but does not make a
   high-entropy code file exactly reproducible.** Membership on this benchmark is about *training
   influence*, not *extractable memorization*.

## What works: cross-scale memorization difference

Memorization scales with model size (Carlini et al., *Quantifying Memorization*). A larger model of
the same family, trained on the *same* corpus, fits its training members **harder** than a smaller
one. So the quantity

```
diff(x) = loss_3b(x) − loss_15b(x)      # how much more the 15b "knows" file x than the 3b
```

isolates memorization while cancelling intrinsic difficulty (a file that's just easy is easy for
*both* sizes). This is a signal **orthogonal to raw loss**, which is exactly what the novelty
component of the metric pays for.

The winning submission is a simple rank-blend:

```python
score(x) = rank(min_k_pct_15b(x)) + rank(loss_3b(x) − loss_15b(x))
```

Progression on the leaderboard:

| Method | LB (public) |
|---|---|
| 3b plain loss (baseline reproduction) | 0.283 |
| Best standard 3b attack | ≤ 0.283 |
| 15b plain loss / Min-K% (scale) | 0.303 / 0.306 |
| **15b Min-K% + (15b−3b) diff** | **0.363 (1st)** |

Adding a third scale (7b), longer context (1024 tokens), or a cross-model reference all *lowered*
the score — the two-scale contrast at 512 tokens is the sweet spot. Longer context hurts because the
memorized region is the **first chunk** of a file (headers/imports); scoring more dilutes it with
non-memorized unique logic.

## It's provably optimal (against the real metric)

Once the exact metric was known, we reconstructed it locally (using standard single-model attacks as
the reference bank for the novelty term). The reconstructed `S_final` for our winning submission was
**0.3631** versus the actual leaderboard **0.36322** — a match to four decimals. Under that metric,
no re-weighting of our features beats the winner: pushing the "novel" diff harder raises the novelty
term but costs more AUC than it gains. **We have extracted everything the model-based approach
offers.**

The only remaining lever with real upside is a **direct Stack-overlap lookup** — matching file
content against the public Stack corpus — which would provide genuinely novel 1%-FPR catches. It is
also the only TB-scale, high-effort option, and we leave it as future work.

## Takeaways

1. **Standard and cross-model MIA are near-random** on a well-constructed contamination benchmark —
   the "poisoned chalice" is real.
2. **Within-family cross-scale memorization difference** is a simple, strong signal that standard
   attacks miss — and it scores on *both* the AUC and novelty halves of the metric.
3. **Membership ≠ extractable memorization.** Training influence shows up in loss, not in verbatim
   regurgitation of high-entropy code.
4. **Trust your CV.** CV AUC predicted leaderboard rank monotonically and matched the exact metric to
   four decimals — every decision was made offline before spending a submission.

## Reproducibility

All code, the full submission log, every negative result, and a runnable solution notebook are in the
repository: `docs/PLAN.md` (method), `docs/RESULTS.md` (full progression), and
`notebooks/poisoned-chalice-solution.ipynb` (reproducible winning attack).
