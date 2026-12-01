# Organiser answers (Kaggle topic 744892, Ali Al-Kaswan)

## Run environment and submission

- One job: 1x A100 80GB, 128 GB RAM, 16 CPU cores, 200 GB storage, 24 h including training and evaluation,
  internet disabled. Container: ghcr.io Poisoned-Chalice/poisoned-chalice-starter.
- The 5 GB limit applies only to the upload form; larger files (base model weights) can be sent another way.
- The target model is a variable in the script; output is a csv with sample_id, membership_score.
- Stage-2 evaluation files: new samples made with the same procedure, same columns as validation.csv, no labels.
- train.csv keeps the Stage-1 labels during Stage 2.
- Shipping pre-trained adapters is fine. Private datasets are fine if it is clear how they were made and they
  can be replicated.

## Reference / helper models

1. To Samia (our team): "Training your reference models on the train.csv labels and combining their scores
   with scores from the target model is fine."
2. To Fire: "the membership signal must come from the target model, so your approach should not be able to
   detect membership without it. An auxiliary model that helps interpret, normalise or calibrate target-model
   outputs is fine. A pipeline that would still work with the target model removed is not. Your described
   setup, with the target model as the primary signal, is within the rules."
3. To us (2026-10-28): the held-out model "might be trained on different data than the original target model so
   the probes should target the model and not the data. This is one of the things that the evaluation on the
   held out model tests indirectly. Using train.csv to calibrate an attack is fine."

## How the target-only solution relates

- Every score comes from a judge built on the target model itself: LoRA classifiers fine-tuned on train.csv
  labels (answer 4: fine) and a probe on the target's hidden states (answer 3: fine). No other model runs at
  Stage 2 and nothing else is fused, so without the target the pipeline cannot score anything.
- Distillation (optional component): five public code models labelled 20,000-60,000 extra code files
  offline; the target judge also trains on those labels. Those models never run at Stage 2 and never score the
  evaluation files; only their labels file is shipped. The organiser has not ruled on this specifically.
- Status of the earlier questions: see below; the 2026-11 answer approves questions 1-4.

## Latest answer to our follow-up questions (~2026-11-16)

We asked: (1) reference models only as a baseline for the target's loss, never scoring membership on their own;
(2) a small combiner trained on train.csv over target signals; (3) a probe on the target's own hidden states
trained on train.csv; (4) fine-tuning the target on train.csv labels; (5) what kind of model the held-out
target is. Answer: "1-4 are all fine. As for 5, it is a decoder only causal language model of a similar size"
(similar to the Stage-1 target, StarCoder2-3b).
