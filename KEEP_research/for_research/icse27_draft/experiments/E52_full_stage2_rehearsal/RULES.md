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

## How the submission relates

- It follows answer 1: helper adapters trained on train.csv labels, combined with the target model's score.
- The target model is required to run (the target LoRA is trained at run time on `MODEL_PATH`).
- Measured on the revealed rows, the five helpers alone score 0.741 and the full mix 0.747 (SCORES.md section 2),
  which is the point answers 2 and 3 address. Our follow-up questions to the organiser (posted 2026-10-28)
  were not answered as of 2026-11-09.

## Latest answer to our follow-up questions (~2026-11-16)

We asked: (1) reference models only as a baseline for the target's loss, never scoring membership on their own;
(2) a small combiner trained on train.csv over target signals; (3) a probe on the target's own hidden states
trained on train.csv; (4) fine-tuning the target on train.csv labels; (5) what kind of model the held-out
target is. Answer: "1-4 are all fine. As for 5, it is a decoder only causal language model of a similar size"
(similar to the Stage-1 target, StarCoder2-3b).
