# Poisoned Chalice (ICSE 2027) — Membership Inference on StarCoder2

Membership Inference Attack (MIA) against `bigcode/starcoder2-3b`: score each code sample by
how likely the model was trained on it. Community competition (Kudos, no Kaggle medal) tied to
ICSE 2027. Value = LLM-security research / PhD alignment.

- **Data:** `Poisoned-Chalice/ICSE-2027-public` (HuggingFace, public) — Go/Java/Python/Ruby/Rust,
  `content` + `membership`.
- **Task:** inference only (no training). Higher score = more likely a training member.
- **Plan & research:** see [`docs/PLAN.md`](docs/PLAN.md).

## Layout
- `data/` — gitignored; datasets land here
- `src/` — scoring + metric + attacks
- `notebooks/` — Kaggle GPU entry point (starter kit)
- `reference/starterkit/` — official ICSE starter repo
