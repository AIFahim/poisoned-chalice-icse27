# Results — CV on public validation (5,000 samples, StarCoder2-3b, max_len=512)

Member rate 0.245, identical in every language (deliberately balanced — no class leak).
All numbers are on the public validation split; the hidden test differs (LB loss-baseline 0.283
= our TPR@~22%FPR), so treat these as a *relative* CV signal.

| attack | AUC | TPR@5%FPR | TPR@1%FPR |
|---|---|---|---|
| neg_loss (baseline) | 0.554 | 0.070 | 0.011 |
| min-k% (20) | 0.556 | 0.070 | 0.011 |
| min-k%++ | 0.541 | 0.064 | **0.016** |
| zlib | 0.507 | 0.065 | 0.013 |
| ref (target − pythia-1.4b) | 0.536 | 0.072 | 0.014 |
| blend (rank: mink++ + ratio + mink) | **0.563** | 0.069 | 0.013 |

Trivial-feature AUC (leak check): char_len 0.515, line_cnt 0.515, avg_line 0.514, others ~0.51
→ no exploitable trivial leak.

## Finding
Standard loss-based MIA is **near-random here (~0.55–0.56 AUC ceiling)** — the "Poisoned Chalice"
premise (naive contamination detection fails) holds empirically. Pythia reference *hurts* (wrong
reference family). No trivial distributional leak. The public leaderboard top (~0.36 in its
metric) is itself modest, i.e. nobody has a silver bullet; it's a marginal-gains game.

## Remaining levers (untried)
1. **Larger same-family model** (StarCoder2-7b / 15b) as target or reference — bigger models
   memorize more, usually the strongest MIA signal. Needs L40S/A100 (available on csgpu).
2. **Direct Stack-overlap lookup** — "member" = in The Stack (a public corpus); content-level
   n-gram/hash/dedup matching against The Stack. Strong in theory, heavy infra.
3. Per-language calibration + metric-specific operating point (once the official metric is known).
