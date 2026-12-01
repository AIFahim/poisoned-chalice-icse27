# Stage 2 variant notebooks (team AlienX)

Ten candidate Stage 2 entries. Every notebook is the **same code**: `src/s2_extract.py`,
`src/s2_lora.py` and `src/s2_entry.py` are inlined. Only the first code cell (the variant config)
differs. Rebuild them with `python kaggle/build_entry_nb.py --variants`.

## Why this design
- **Rule 5.d (added 2026-10-01):** the membership signal must come from the target model. Every
  feature here comes from the target: its hidden states, its own token probabilities, and a LoRA
  fine-tune of the target itself. There are no lookups, no other models and no auxiliary datasets,
  so nothing has to be published.
- **Stage 2 = an unseen model + unseen files.** Probes and LoRA are trained at runtime on the Stage 1
  labels. Members are exact duplicates in Stack v1 and v2 for any Stack-trained model, so the labels
  stay valid.
- **Robustness:**
  - A zero-shot score is written within about 15 minutes, then overwritten by each better stage.
    A crash or timeout still leaves a scored file.
  - The budget planner measures throughput and uses both GPUs.
  - fp16 is used on T4.
  - OOM safety: a file that cannot fit even at minimum size gets neutral features and the run
    moves on.
- **The LoRA stage cannot hurt.** Its blend weight is chosen on 1,500 held-out labeled rows. A
  weak LoRA gets weight 0 to 0.3.

## Honest numbers (leave-one-model-out rehearsal; held-out fold; S = 1/2(AUC + novelty proxy))

| Stand-in hidden model | Probe | Probe + LoRA (adaptive) |
|---|---|---|
| StarCoder2-3b | 0.572 | 0.599 |
| Mellum-4B | 0.568 | 0.659 |
| SmolLM2-1.7B | 0.487 | 0.518 |

- The Kaggle T4x2 run of the probe-only entry scored **public LB 0.58390**, from the artifact itself.
- The old 0.777 blend uses non-target models (CodeLlama/Qwen/15b). It is not reproducible by the
  Stage 2 notebook and is at risk under Rule 5.d.

## Variants
| # | config | lever |
|---|---|---|
| v01 | defaults | bagged probe + 2-epoch half-depth LoRA, adaptive blend |
| v02 | `PC_SKIP_LORA=1` | safety floor, fastest (runtime is the tie-breaker) |
| v03 | 3 epochs | more LoRA training |
| v04 | LoRA 1024 tokens | reads more of each file |
| v05 | depth 0.75 | more LoRA capacity |
| v06 | hard negatives x2 | aims at the 1%-FPR region (the novelty half) |
| v07 | random windows + 4-window scoring | whole-file coverage |
| v08 | rank 128, lr 5e-5 | more LoRA capacity |
| v09 | 2 LoRA seeds per GPU | ensemble |
| v10 | 3 ep + hardneg + whole-file | combined |

Public-LB scores of each variant are in `RESULTS.md` once the runs finish.
