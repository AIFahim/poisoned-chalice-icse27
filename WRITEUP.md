# Activation Probing Wins the "Poisoned Chalice" Benchmark

**A 1st-place solution to the ICSE 2027 "Poisoned Chalice of LLM Evaluation" competition (public LB 0.517) - every standard membership-inference attack is near-random; a linear probe on intermediate model activations wins by a wide margin.**

---

## Summary

The task is a **membership inference attack (MIA)** against `bigcode/starcoder2-3b`: predict whether
each code file was in the model's training corpus (The Stack). The benchmark is deliberately hard -
naive contamination detection is meant to fail, and it does: **loss, Min-K%, Min-K%++, zlib,
cross-model reference calibration, and verbatim extraction are all near-random (AUC 0.51-0.56).**

Two things worked, in order of strength:

1. **Cross-scale memorization difference** (`loss_3b - loss_15b`) - a file the 15b fits much better
   than the 3b is likely a member. Reached **LB 0.363** (AUC 0.679), our best *loss-based* result.
2. **The winner: a linear probe on StarCoder2-15b's intermediate activations** (SERSEM-style).
   Mean-pool hidden states, train a strong-L2 logistic probe on the 2,500 labeled rows: 5-fold OOF
   AUC **0.738**, and because activations are *orthogonal to loss*, it also catches members standard
   attacks miss - so it lifts BOTH halves of the metric. **LB 0.51733, 1st place by a wide margin**
   (next team 0.362).

## The setup

- **Target:** `bigcode/starcoder2-3b` (public, fixed). We attack it by inference only - no training.
- **Data:** `Poisoned-Chalice/ICSE-2027-public` (HuggingFace) + the Kaggle `validation.csv`
  (2,500 labeled rows for local CV, 2,500 held-out rows scored by the leaderboard).
- **Metric:** `S_final = 1/2(AUC-ROC + S_novelty)`. The novelty term rewards catching members *at 1%
  FPR* that a bank of reference attacks miss: `w_i = 1 - k_i/N`, summed over caught members and
  normalized. So an attack that finds *different* members than standard attacks is explicitly
  rewarded - a crucial detail.

## What doesn't work (and why)

We ran the full standard MIA toolkit through a faithful local harness (real scorer, StarCoder2 on a
GPU cluster), validating each on labeled data before ever spending a submission.

| Attack | CV AUC | Verdict |
|---|---|---|
| Negative loss (baseline) | 0.554 | near-random |
| Min-K% / Min-K%++ | 0.55-0.56 | no better than loss |
| zlib-normalized loss | 0.51 | worse |
| Reference ratio vs Pythia-1.4b | 0.54 | *hurts* (bad reference) |
| Reference ratio vs DeepSeek-Coder-6.7b | 0.57 | still worse than scale-diff |
| Verbatim extraction (greedy generation) | 0.51 | **random** |

Two findings stand out:

1. **Cross-model calibration fails** because strong code models (DeepSeek, Qwen, CodeLlama) all
   trained on public GitHub that *overlaps* The Stack - their loss correlates with StarCoder2's, so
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
diff(x) = loss_3b(x) - loss_15b(x)      # how much more the 15b "knows" file x than the 3b
```

isolates memorization while cancelling intrinsic difficulty (a file that's just easy is easy for
*both* sizes). This is a signal **orthogonal to raw loss**, which is exactly what the novelty
component of the metric pays for.

The winning submission is a simple rank-blend:

```python
score(x) = rank(min_k_pct_15b(x)) + rank(loss_3b(x) - loss_15b(x))
```

Progression on the leaderboard:

| Method | LB (public) |
|---|---|
| 3b plain loss (baseline reproduction) | 0.283 |
| Best standard 3b attack | <= 0.283 |
| 15b plain loss / Min-K% (scale) | 0.303 / 0.306 |
| **15b Min-K% + (15b-3b) diff** | **0.363 (1st)** |

Adding a third scale (7b), longer context (1024 tokens), or a cross-model reference all *lowered*
the score - the two-scale contrast at 512 tokens is the sweet spot. Longer context hurts because the
memorized region is the **first chunk** of a file (headers/imports); scoring more dilutes it with
non-memorized unique logic.

## The metric, and why cross-scale was a local optimum

Once the exact metric was known, we reconstructed it locally (using standard single-model attacks as
the reference bank for the novelty term). The reconstructed `S_final` for our winning submission was
**0.3631** versus the actual leaderboard **0.36322** - a match to four decimals. Under that metric,
no re-weighting of our features beats the winner: pushing the "novel" diff harder raises the novelty
term but costs more AUC than it gains. **We have extracted everything the model-based approach
offers.**

The only remaining lever with real upside is a **direct Stack-overlap lookup** - matching file
content against the public Stack corpus - which would provide genuinely novel 1%-FPR catches. It is
also the only TB-scale, high-effort option, and we leave it as future work.

## The winner: an activation probe

Last year's competition report was the key hint: the winning method (SERSEM) reached AUC 0.773 via
*probes of intermediate transformer activations*, while loss/Min-K baselines sat at ~0.59. We
implemented it:

1. Run each file through StarCoder2-15b with `output_hidden_states=True`.
2. Mean-pool the token hidden states at four depths (layers 10/20/30/40) -> a 24,576-dim vector.
3. Train a strong-L2 logistic regression on the 2,500 labeled rows; evaluate with 5-fold OOF.

Result: **OOF AUC 0.738**, submitted -> **LB 0.51733** (from the 0.363 cross-scale version). The jump
is large because the probe is *orthogonal to loss*: it raises the AUC half (0.738) **and** the
novelty half (~0.30 - it catches members no loss-based reference attack finds).

Tuning confirmed this is the ceiling of the method: adding loss/entropy/cross-scale scalars to the
probe (OOF 0.741) and richer 8-layer + last-token extraction (OOF 0.732) did **not** help - with only
2,500 labeled rows, extra features overfit. The simple 4-layer mean-pool probe is optimal.

## Takeaways

1. **Standard and cross-model MIA are near-random** on a well-constructed contamination benchmark -
   the "poisoned chalice" is real.
2. **A linear probe on intermediate activations wins** (LB 0.517) - hidden states carry a
   membership signal orthogonal to loss, scoring on *both* the AUC and novelty halves of the metric.
   Cross-scale memorization difference (LB 0.363) was the best *loss-based* method.
3. **Membership != extractable memorization.** Training influence shows up in loss, not in verbatim
   regurgitation of high-entropy code.
4. **Trust your CV.** CV AUC predicted leaderboard rank monotonically and matched the exact metric to
   four decimals - every decision was made offline before spending a submission.

## Reproducibility

All code, the full submission log, every negative result, and a runnable solution notebook are in the
repository: `docs/PLAN.md` (method), `docs/RESULTS.md` (full progression), and
`notebooks/poisoned-chalice-solution.ipynb` (reproducible winning attack).
