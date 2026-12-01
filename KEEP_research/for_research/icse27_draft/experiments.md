# Poisoned Chalice (ICSE 2027) - complete experiment log, team AlienX

Membership inference on code language models. Compiled 2026-11-22 from the repository, the Sonic job logs, the
Kaggle submission history (read-only API listing, 2026-10-05 to 2026-11-20, saved as
`experiments/E00_task_metric_setup/kaggle_submissions_2026-10-05_to_11-20.csv`) and the team's notes.
Written as raw material for the competition paper. Each experiment has a folder under `experiments/` with the
scripts, logs and small result files that belong to it.

How to read the numbers:

- **honest S** = S computed on the 2,500 revealed validation rows by a pipeline in which no component was trained
  on, or tuned on, those rows. This is the number to trust for Stage 2.
- **LB** = Kaggle public leaderboard. The public LB scores all 5,000 validation rows, **including the 2,500
  rows whose labels were published** (verified 2026-10-07, E44). Each LB number below is tagged:
  - `LB honest` - no component was trained on revealed validation labels (blend weights may still have been
    chosen by LB feedback; this is noted where it applies).
  - `LB inflated` - at least one component was trained on the revealed rows, or the revealed labels were
    pasted into the file. Copying the revealed labels alone, with a constant 0.5 elsewhere, already scores
    0.68209.
- **val AUC** (Stage 1) = AUC on the 2,500 revealed rows of a model trained only on train.csv. The HF fine-tunes
  of Stage 1 also used these rows to choose checkpoints (eval set), which is a mild selection leak.
- "not recorded" means the number is not in any file we could find.

---

## 1. Summary table

Verdict key: **kept** = in a final or best submission; **step** = produced a new best and was built on;
**neg** = negative or null result; **diag** = diagnostic / measurement; **infra** = tooling.

| ID | name | honest score (revealed rows unless noted) | leaderboard | verdict |
|---|---|---|---|---|
| E00 | Task, data, metric, local harness | - | - | infra |
| E01 | Loss / Min-K% / Min-K%++ / zlib / Pythia ref on SC2-3b | AUC 0.507-0.563 | 0.2765-0.2830 (honest) | neg (baseline) |
| E02 | StarCoder2-15b as scorer | AUC 0.608 / 0.614 | 0.30302 / 0.30643 (honest) | step |
| E03 | Cross-scale loss difference 15b vs 3b | AUC 0.679, metric proxy 0.3631 | 0.36322 (honest) | step (#1 then) |
| E04 | Third scale (7b), logistic blends | AUC 0.637-0.676 | not submitted | neg |
| E05 | 1,024-token context | AUC 0.670 | not recorded | neg |
| E06 | DeepSeek-Coder reference ratio | AUC 0.566 (blend 0.654) | not recorded | neg |
| E07 | Exact metric reconstruction | proxy 0.3631 vs LB 0.36322 | - | diag |
| E08 | Verbatim extraction | AUC 0.510-0.512 | not submitted | neg |
| E09 | SERSEM-style entropy weighting of logits | AUC ~0.66 | 0.3589 (honest) | neg |
| E10 | Linear probe on SC2-15b activations, 2,500 rows | 5-fold OOF AUC 0.738 | 0.51733 (inflated) | step |
| E11 | Probe + scalars; 8-layer + last-token | OOF 0.741 / 0.732 | not submitted | neg |
| E12 | Probes on 3b/7b/15b, ensembles | OOF 0.683-0.738 | not submitted | neg |
| E13 | Probe on 20k train.csv rows + novelty blend | val AUC 0.843 | 0.5085 alone (honest); 0.59966 blend (inflated) | step |
| E14 | Probe on all 49,040 train rows | val AUC 0.8698 | 0.5540 alone (honest); 0.63496 blend (inflated) | step |
| E15 | QLoRA classifier, 15b, rank 16 | eval AUC 0.8410 | 0.4971 alone (honest); 0.65102 blend (inflated) | step |
| E16 | Probe on fine-tuned backbone (ft2) | val AUC 0.8943 | 0.68402 blend (inflated) | step |
| E17 | Frozen + fine-tuned fusion probe, blend grid | val AUC 0.8924 | 0.70119 (inflated) | step |
| E18 | Searched blends, anti-reference penalty | split-half 0.5802 | <= 0.64706 (inflated) | neg |
| E19 | Mellum-4B transfer test | val AUC 0.8501 | 0.53314 alone (honest) | diag |
| E20 | First Stage-2 notebook (runtime frozen probe) | holdout AUC 0.8489 | Kaggle v1 crashed | infra |
| E21 | 2,048-token rich pooling | val AUC 0.8598-0.8711 | not recorded | neg |
| E22 | Novelty-weighted / TPR-targeted probe objectives | TPR 0.2922 vs 0.3396 | not recorded | neg |
| E23 | valtrain, 5-seed ft2, 15b+Mellum fusion | val AUC 0.8842 / 0.8996 / 0.8818 | 0.70146 / 0.70111 (inflated) | kept (in mix) |
| E24 | Frozen Qwen-32B / DeepSeek-33B probes | val AUC 0.8935 / 0.8883 | 0.57016 / 0.57171 alone (honest) | kept (Qwen) |
| E25 | Weighted multi-model ensemble | split-half proxy 0.6351 | 0.70918 (inflated) | step |
| E26 | Retrained backbone r64 + MLP (ft3) | eval AUC 0.9133; probe 0.9094 | 0.73248 -> 0.73440 (inflated) | step |
| E27 | rsLoRA rank 128 | eval AUC 0.58 (config error) | - | neg (invalid) |
| E28 | Selective Min-K% pooling of activations | val AUC 0.9120, TPR 0.3339 | 0.73741 (inflated) | step |
| E29 | Probe hyper-parameter sweep | val AUC 0.9110 | 0.73306 (inflated) | neg |
| E30 | +300k FSE-2026 training rows | val AUC 0.8075 (-0.099) | not recorded | neg |
| E31 | Rank-region (top-slice) blending | - | 0.73741 = baseline (inflated) | neg |
| E32 | QLoRA fine-tune of Qwen2.5-Coder-32B + probe (qw3) | eval AUC 0.9217; probe AUC 0.9302 | 0.64776 probe / 0.65379 clf alone (honest) | kept |
| E33 | Context 512 vs 2,048 vs 4,096 (Qwen ft) | +0.0074 AUC at 2,048 | 0.66654 alone (honest) | kept |
| E34 | Low-FPR tail loss on qw3 features | not recorded | not recorded | neg |
| E35 | Full fine-tune of Qwen3.5-4B | eval AUC 0.8688 | 0.56288 alone (honest) | kept (small weight) |
| E36 | Final Stage-1 ensembles with foreign fine-tuned backbones | - | best 0.77961 (inflated) | final Stage-1 best |
| E37 | Probe on the target SC2-3b itself | not recorded | 0.51690 alone (honest) | diag |
| E38 | Leave-one-model-out rehearsal, runtime probes | S 0.49-0.57 | - | step (Stage 2) |
| E39 | 51.5k-row OOF CV; rich features; FSD | OOF S 0.519-0.543 | - | neg |
| E40 | Runtime LoRA on the target (LayerNorm head) | Mellum S 0.659 (blend) | - | step |
| E41 | Kaggle T4 entry v1 / v3 | - | 0.58390 / 0.60323 (inflated) | infra |
| E42 | Variant notebooks v01-v25 | - | 0.61789-0.74479 (inflated) | neg (leak artifact) |
| E43 | T4-budget emulation e1-e8, k01-k04 | - | 0.62270-0.73406 (inflated) | neg (leak artifact) |
| E44 | Leak diagnostic: revealed labels | - | 0.68209 labels only | diag (decisive) |
| E45 | Honest re-runs h1-h4 | - | 0.53414-0.59170 (honest) | diag |
| E46 | Target + CodeLlama-34B reference adapter | - | 0.595-0.675 (honest) | step |
| E47 | Helper LoRA classifiers (7 public models) + target LoRAs | S 0.514-0.673 each | - | kept |
| E48 | DeepSeek-6.7B tuning sweep | S 0.569-0.646 | - | neg (noise level) |
| E49 | Honest blends, post-processing, stacking | **S 0.7467**, AUC 0.953 | 0.72828 (honest, E66) | kept (helper solution) |
| E50 | Model-free bias check | shortcut AUC 0.612 / 0.683 | - | diag |
| E51 | Helper trimming / packaging | rank corr 1.0000 | - | infra |
| E52 | Full Stage-2 rehearsal (helper solution) | S 0.7314, AUC 0.9524 | - | kept |
| E53 | Raw target attacks + logistic calibrator | S 0.20-0.31 raw; 0.30-0.35 calibrated | - | neg |
| E54 | Gradient/FFN/hist families, FSD, small refs | S 0.341-0.428 | - | neg |
| E55 | Dependency test of references | refs alone 0.307-0.470 | - | diag |
| E56 | Calibrated entry: H100 rehearsal, Kaggle T4 | S 0.389 (H100); 0.347 (T4) | 0.34526 (honest) | rejected |
| E57 | Target LoRA sweep (depth, length, epochs, rank, lr) | SC2-3b 0.514 -> 0.601 | - | step |
| E58 | Revealed rows (cross-fitted), self-training | no gain | - | neg |
| E59 | Pair structure and FSE overlap checks | - | - | diag |
| E60 | Distillation labels from helpers (kd20/kd60) | SC2-3b 0.634 | - | kept (target-only) |
| E61 | Target hidden-state probe | S 0.489-0.564 | - | kept (target-only) |
| E62 | Target-only ensembles + Kaggle check | **S 0.6631** | 0.63368 (honest); 0.62421 no KD (honest) | kept (target-only) |
| E63 | Stuck-start restart guard | 13 of 54 logged runs stuck | - | infra |
| E64 | Kaggle T4 research-methods notebook | in-notebook S 0.438 | 0.44318 (honest) | neg |
| E65 | Kaggle T4 LoRA notebook | in-notebook S 0.549 | 0.55815 (honest) | neg (budget-limited) |
| E66 | Main mix on Kaggle, with and without labels | 0.7467 | 0.72828 honest / 0.88990 inflated / 0.72341 helpers only | diag |
| E67 | Target-swap robustness of the mix | 0.674-0.712 (LB-style S) | - | diag |
| E68 | Simple average vs learned weights | 0.716 vs 0.709 / 0.689 | - | kept (simple average) |
| E69 | Why 3 epochs | 3 ep 0.601 vs 5 ep 0.600 | - | diag |
| E70 | Post-hoc blend searches over saved files | - | 0.69160-0.78312 (mixed; see entry) | diag |

## 2. Timeline

| dates (2026) | phase | experiments | best result at the end of the phase |
|---|---|---|---|
| Sep 5 | Stage 1: loss attacks | E00-E09 | LB 0.36322 (honest), 1st place |
| Sep 5 | Stage 1: activation probe | E10-E12 | LB 0.51733 (inflated) |
| Sep 5 | Stage 1: train.csv data | E13-E14 | LB 0.63496 (inflated) |
| Sep 5-6 | Stage 1: fine-tuning + fusion | E15-E18 | LB 0.70119 (inflated) |
| Sep 6-9 | Stage 2 awareness: transfer test, first notebook | E19-E20 | - |
| Sep 7-10 | Stage 1: multi-model ensemble | E21-E25 | LB 0.70918 (inflated) |
| Sep 10-12 | Stage 1: ft3 backbone, selective pooling | E26-E31 | LB 0.73741 (inflated) |
| Sep 12-Oct 9 | Stage 1: foreign fine-tuned backbones | E32-E37 | LB 0.77961 (inflated) |
| Oct 1 | Rule 5.d added by the organisers (signal must come from the target model) | - | - |
| Oct 5-11 | Stage 2: target-only runtime notebook, variants, leak discovery, honest re-runs | E38-E46 | honest LB 0.586 target-only; 0.670-0.675 with a CodeLlama-34B reference |
| Oct 14 | Organiser: "a pipeline that would still work with the target model removed is not [allowed]" | - | - |
| Oct 20-26 | Stage 2: helper LoRA classifiers, package, rehearsal | E47-E52 | honest S 0.7467; rehearsal 0.7314 |
| Oct 28 | Organiser: probes "should target the model and not the data" | - | - |
| Oct 30-Nov 9 | Stage 2: calibrated target-only attack | E53-E56 | honest S 0.389 (rejected by the user as too low) |
| Nov 9-19 | Stage 2: target-only campaign (goal 0.75) | E57-E65 | honest S 0.6631; LB 0.63368 (honest) |
| ~Nov 13-16 | Organiser: questions 1-4 (reference baselines, combiner, target probe, target fine-tuning) "are all fine"; held-out model is "a decoder only causal language model of a similar size" | - | - |
| Nov 18-22 | Final checks: Kaggle checks, robustness, weighting | E66-E70 | main mix LB 0.72828 (honest) |

## 3. The task and the metric (shared by every experiment)

- **Task.** Score each code file (Go, Java, Python, Ruby, Rust) by how likely it was in the target model's
  training data. Stage-1 target: `bigcode/starcoder2-3b` (SC2-3b). Member = exact duplicate in both The Stack v1
  and v2; non-member = no duplicate in either (both labels come from The Heap; HF dataset card).
- **Data.** `train.csv` 49,040 labelled rows (50% members, 50% in every language). `validation.csv` 5,000 rows,
  1,000 per language; 2,500 have revealed labels (~49% members); the other 2,500 are hidden and scored by Kaggle.
  (docs/RESULTS.md reports a member rate of 0.245 for validation; that figure counts all 5,000 rows, of which only
  the revealed half has labels.)
- **Metric.** `S = 1/2 (AUC + S_novelty)`.
  Novelty: pick the threshold at 1% FPR; each member above it is a "caught" member i with weight
  `w_i = 1 - k_i / N`, where k_i is how many of the N reference attacks also catch i at 1% FPR.
  `S_novelty = sum_{i caught} w_i / sum_{i in members} w_i` (docs/RESULTS.md; E07). Because 96.8% of members are
  caught by no reference attack (mean w_i = 0.9873, `probe_tail.py` docstring), `S_novelty ~ TPR@1%FPR` here.
- **Our local reference sets.** (a) Stage 1 and most of Stage 2: N = 4 attacks on SC2-3b - loss, Min-K% (k=20%),
  Min-K%++ (k=20%), zlib (`src/s2x_blend.py`: `(1 - k/4)`). (b) From 2026-11-19: N = 2, the competition's SERSEM
  and CalibratedProbs columns shipped with the data (`src/s5_main.py`, `src/s6_weights.py`, `(1 - k/2)`). The
  second tracks the LB more closely and gives lower numbers (0.716 instead of 0.747 for the same mix).
- **Attack formulas used throughout** (token t of a file of T tokens, p(x_t | x_<t) from the model):
  - loss: `L(x) = -(1/T) sum_t log p(x_t | x_<t)`; score `-L(x)` (`neg_loss`).
  - Min-K% Prob (Shi et al.): mean of the lowest k% token log-probs, k = 20%.
  - Min-K%++ (Zhang et al.): per token `z_t = (log p(x_t|x_<t) - mu_t) / sigma_t`, with mu_t, sigma_t the mean and
    std of log p(v | x_<t) under the model's own distribution over the vocabulary; mean of the lowest 20% of z_t.
  - zlib (Carlini et al.): `-L(x) / len(zlib.compress(x))` (`src/attacks.py`; later scripts use the zlib ratio).
  - reference ratio: `-L_target(x) + L_ref(x)`.
  - cross-scale difference: `d(x) = L_3b(x) - L_15b(x)`.
- **Per-language rank fusion** (Stage 2): for judge j and language l with n_l files,
  `r_{j,l}(s) = rank of s among the files of language l / n_l` (0..1]; the final score of a file is
  `(1/J) sum_j r_{j,l}(s_j)`. Only the order inside each language matters.
- **Selection split** (Stage 2 LoRA training): train rows with `int(md5(sample_id), 16) % 33 == 0` (1,518 rows)
  are never trained on and only choose the best checkpoint; the remaining 47,522 are trained on
  (`src/s2x_ref.py` line 62; logs print "train rows 47522 (members 0.500), selection rows 1518").
- **LoRA** (all our Stage-2 fine-tunes, built-in implementation in `src/s2_lora.py`):
  `y = W x + (alpha / r) B A x`, A in R^{r x d_in}, B in R^{d_out x r}, B initialised to 0, W frozen;
  alpha = 2r, dropout 0.05, on every linear layer of the kept decoder layers. Head: masked mean of the last kept
  hidden state -> LayerNorm -> Linear -> 1 logit; loss = BCE.
- **Hardware.** Sonic cluster (UCD): L40S 48 GB, A100-PCIE 40 GB, H100 NVL/PCIe, V100; per-user quota about 4 GPUs.
  Kaggle: 2x T4 (16 GB each), 30 GPU-hours a week. Organisers' Stage-2 job: 1x A100 80 GB, 128 GB RAM, 16 CPUs,
  200 GB disk, 24 h, internet off.

## 4. Rules context (why several decisions were taken)

Source: Kaggle discussion topic 744892 (organiser Ali Al-Kaswan); full notes in
`final_notebook_alt_docs/RULES.md` and `final_notebook_docs/RULES.md` (copied into E52 and E62).

1. **Two stages.** Stage 1 is the Kaggle LB on a CSV. The final ranking is Stage 2: the notebook is re-run
   unmodified "against a different set of files and a target model that is not disclosed".
2. **Rule 5.d (added 2026-10-01).** "The membership signal of a Submission must be derived from the target
   model"; lookup tables, matching against training corpora and metadata proxies are banned, and lookup
   submissions were invalidated. This closed the Stack/Heap hash lookup used by the team "fire" (see 4.7).
3. **Dependency test (2026-10-14, answer to team fire).** "The membership signal must come from the target model,
   so your approach should not be able to detect membership without it. An auxiliary model that helps interpret,
   normalise or calibrate target-model outputs is fine. A pipeline that would still work with the target model
   removed is not." This is why E55 measures every reference model alone and why E66 submitted the helper mix
   without the target.
4. **Answer to our team (Samia).** "Training your reference models on the train.csv labels and combining their
   scores with scores from the target model is fine." Shipping pre-trained adapters is fine; packages above the
   5 GB upload limit can be sent as a link. This allowed the helper solution (E47-E52).
5. **2026-10-28.** The held-out model "might be trained on different data than the original target model so the
   probes should target the model and not the data ... Using train.csv to calibrate an attack is fine." This
   triggered the calibrated target-attack design (E53-E56): content classifiers trained on train.csv may not
   transfer to a model trained on other data.
6. **~2026-11-13 to 11-16.** Our five follow-up questions: (1) reference models only as a baseline for the target's
   loss, (2) a combiner trained on train.csv over target signals, (3) a probe on the target's own hidden states,
   (4) fine-tuning the target on train.csv labels, (5) what the held-out model is. Answer: "1-4 are all fine. As
   for 5, it is a decoder only causal language model of a similar size" (similar to SC2-3b). This approved the
   target-only campaign (E57-E65).
7. **Context: team "fire".** The Stage-1 leader used a SHA-256 lookup of each file into The Heap's
   `exact_duplicates_stackv2` column; its public notebook also copied the revealed validation labels by default.
   Banned by Rule 5.d. fire reached public LB 1.00000 on 2026-10-09, which no model can reach on the hidden half.
   Public material archived read-only in `fire/` (README there). We never used a lookup.
8. **Our own constraints** (user instructions): nothing is published publicly while the competition runs; the
   Stage-2 entry must therefore be self-contained or shipped privately.

---

## 5. Experiments

Paths: `src/...`, `scripts/...`, `kaggle/...` are repo paths. `models/...` is the local copy of the Sonic
artifacts (synced by `scripts/sync_ckpts.sh`); `/scratch/25275311/...` is Sonic scratch (not backed up) and is
named only where no local copy exists. `models/submissions/` and the repo root hold the Stage-1 submission CSVs.

### Phase 1 - Stage 1, loss-based attacks on a frozen model (2026-09-05)

#### E00 - Task, data, metric and local harness

- **Why.** Before spending submissions we needed a local scorer that reproduces the leaderboard, and the exact
  metric (the starter kit only reported AUC; LB values below 0.5 suggested a low-FPR metric).
- **Methodology.** Data from HF `Poisoned-Chalice/ICSE-2027-public` and the Kaggle CSVs. `src/metric.py`
  computes AUC and TPR at a fixed FPR (`tpr_at_fpr`: highest TPR with FPR <= target). Models run on Sonic
  (StarCoder2-15b with `device_map` over 2 GPUs). Leak check: AUC of trivial features (char length 0.515, line
  count 0.515, average line length 0.514, others ~0.51) -> no exploitable trivial leak. The full metric was
  reconstructed in E07.
- **Code / scripts.** `src/metric.py`; planning in `docs/PLAN.md`; logs `docs/RESULTS.md`, `CHANGELOG.md`,
  `WRITEUP.md`, `HANDOFF_CONTEXT.md`, `docs/submission_report.html` (+ `src/make_report.py`,
  `src/export_analysis.py`, `docs/analysis/*.csv`); tracking notebook `notebooks/poisoned-chalice-solution.ipynb`;
  starter kit `notebooks/starter-kit-icse-27.ipynb`.
- **Weights / artifacts.** Data `data/train.csv` (331 MB), `data/validation.csv` (39 MB) - not copied.
- **Results.** Harness reproduced the public baseline exactly (E01: LB 0.28298 for plain loss).
- **What we learned.** "Trust your CV": CV AUC predicted LB rank monotonically for the loss-based phase
  (0.541->0.276, 0.554->0.283, 0.608->0.303, 0.614->0.306, 0.661->0.349, 0.679->0.363). This stopped holding once
  components trained on revealed rows entered the blends (E17 onwards).
- **Folder.** `experiments/E00_task_metric_setup/` (also holds the Kaggle submission history 2026-10-05..11-20).

#### E01 - Standard attacks on StarCoder2-3b (loss, Min-K%, Min-K%++, zlib, Pythia reference)

- **Why.** Establish the baseline and test the cheap literature attacks (docs/PLAN.md attack menu, ranked by
  expected payoff: Min-K%, Min-K%++, zlib, reference ratio, ensemble).
- **Methodology.** One forward pass of SC2-3b per file, first 512 tokens (`--max-length 512`), fp16. Scores:
  neg_loss, mink20, mink20pp, zlib (formulas in section 3). Reference: EleutherAI/pythia-1.4b neg_loss,
  ratio = target - reference (`src/ref_score.py`, `src/combine.py`). Rank blend of mink++ + ratio + mink.
  Evaluated on the revealed validation rows.
- **Code / scripts.** `src/baseline_loss.py`, `src/attacks.py`, `src/submit_score.py` (`--score-col`),
  `src/ref_score.py`, `src/combine.py`.
- **Weights / artifacts.** Public models only. Attack scores for validation: `models/s2r/x/scores_attacks_full.csv`
  (later reused as the novelty reference bank); CSVs `models/submissions/sub_negloss.csv`, `sub_mink20.csv`,
  `sub_blend.csv`.
- **Results (CV on revealed rows).** neg_loss AUC 0.554 (TPR@1% 0.011); Min-K% 0.556 (0.011); Min-K%++ 0.541
  (0.016); zlib 0.507 (0.013); Pythia ratio 0.536 (0.014); rank blend 0.563 (0.013).
  LB (honest): plain loss 0.28298 (reproduces the public baseline), Min-K%++ 0.27646, 3b blend 0.28178.
- **What we learned.** Standard MIA is near random here (~0.55 AUC ceiling), which is the "poisoned chalice"
  premise. A wrong-family reference (Pythia) hurts. Next lever: a larger model of the same family.
- **Folder.** `experiments/E01_baseline_attacks_sc3b/`

#### E02 - StarCoder2-15b as the scorer

- **Why.** Larger models memorise more (Carlini et al., Quantifying Memorization); the 15b shares the 3b's
  training corpus.
- **Methodology.** Same single-pass attacks with `bigcode/starcoder2-15b` (fp16, two GPUs), 512 tokens.
- **Code / scripts.** `src/submit_score.py --model bigcode/starcoder2-15b`.
- **Weights / artifacts.** Score file `scores_submit_15b.csv` on Sonic (`/home/people/25275311/mia/`); no local
  copy found.
- **Results.** CV AUC: 15b loss 0.608, 15b Min-K% 0.614. LB (honest): 0.30302 and 0.30643.
- **What we learned.** Scale helps a little. It also suggested comparing scales directly (E03).
- **Folder.** `experiments/E02-E03_scale_and_cross_scale/`

#### E03 - Cross-scale memorisation difference (15b vs 3b)

- **Why.** A file the 15b fits much better than the 3b should be a member; the difference cancels intrinsic
  difficulty (an easy file is easy for both).
- **Methodology.** `d(x) = L_3b(x) - L_15b(x)` (in code `neg_loss_15b - neg_loss_3b`). Rank blends:
  `blend15_diff = rank(mink20_15b) + rank(d)`; `blend_all = rank(nl_15b) + rank(mink20_15b) + rank(d)`.
  512 tokens.
- **Code / scripts.** `src/xscale.py`.
- **Weights / artifacts.** `models/submissions/sub_blend15_diff.csv`, `sub_xscale_*.csv`, `sub_pure_diff.csv`.
- **Results.** CV AUC 0.661 (blend_all) and 0.679 (blend15_diff). LB (honest): 0.34912 and **0.36322** (1st place
  at the time). Metric proxy 0.3631 (E07).
- **What we learned.** Best loss-based method. Its signal is partly orthogonal to plain loss, which the novelty
  term pays for. E04-E08 tested whether the loss family had more to give.
- **Folder.** `experiments/E02-E03_scale_and_cross_scale/`

#### E04 - Third scale (7b) and logistic blends

- **Why.** A richer cross-scale curve (3b/7b/15b) might isolate memorisation better.
- **Methodology.** Add StarCoder2-7b scores; all pairwise diffs (15-3, 15-7, 7-3, Min-K diffs); rank blends;
  logistic regression (C=0.5, standardised) over 12 scale features and over the 2 winning features, 5-fold OOF on
  the revealed rows.
- **Code / scripts.** `src/xscale3.py`, `src/fitblend.py`.
- **Weights / artifacts.** `models/submissions/sub_3scale_best.csv`, `sub_logistic.csv`.
- **Results.** 3-scale rank blends CV AUC 0.637-0.674; logistic on 12 features OOF 0.6741; logistic on 2 features
  0.6766; all below 0.6794.
- **What we learned.** The 7b dilutes the 15b-3b contrast; fitted blends overfit slightly. Model-scale ceiling
  ~0.68 CV / LB 0.363.
- **Folder.** `experiments/E04_third_scale_logistic/`

#### E05 - Longer context (1,024 tokens)

- **Why.** 512 tokens truncate most files; maybe more text means more signal.
- **Methodology.** Re-score 3b and 15b at `max_length=1024`, same blends.
- **Code / scripts.** `src/xscale1024.py`.
- **Weights / artifacts.** `models/submissions/sub_1024_blend.csv`.
- **Results.** AUC@512 vs @1024: 15b loss 0.608 vs 0.587; 15b Min-K% 0.614 vs 0.593; winning blend 0.679 vs 0.670.
  LB: not recorded.
- **What we learned.** For loss attacks the signal concentrates in the first chunk (headers, imports); more tokens
  dilute it. 512 stayed the default for loss features. (Later, for activation pooling with token selection, 2,048
  tokens did help - E28, E33.)
- **Folder.** `experiments/E05_context_1024/`

#### E06 - DeepSeek-Coder reference ratio

- **Why.** Reference calibration (target loss minus a non-member model's loss) is usually the biggest win over raw
  loss; Pythia (E01) was the wrong family, so try a strong code model.
- **Methodology.** DeepSeek-Coder neg_loss and Min-K% on validation (WRITEUP: DeepSeek-Coder-6.7b);
  `r15_ds = nl15 - nl_ds`, `r3_ds = nl3 - nl_ds`, blends with the cross-scale diff.
- **Code / scripts.** `src/xscale_ds.py`.
- **Weights / artifacts.** `models/submissions/sub_ds_best.csv`.
- **Results.** Ratio AUC 0.566 (WRITEUP: 0.57); best blend with DeepSeek 0.654 < 0.6794.
- **What we learned.** Strong code models were trained on GitHub that overlaps The Stack, so their loss correlates
  with StarCoder2's and the ratio cannot isolate membership. Within-family scale difference beats cross-model
  calibration. (This reappears in Stage 2: E53-E55.)
- **Folder.** `experiments/E06_deepseek_reference/`

#### E07 - Exact metric reconstruction and novelty-aware weighting

- **Why.** The metric was confirmed as `1/2(AUC + S_novelty)`; we needed a local estimate that includes novelty.
- **Methodology.** Reference bank = standard single-model attacks (loss/Min-K family on 3b/7b/15b); for each member
  k_i = number of reference attacks catching it at 1% FPR; `w_i = 1 - k_i/N`; S_novelty as in section 3. Then a
  weight sweep that pushes the "novel" diff harder (diff_heavy = 2x diff).
- **Code / scripts.** `src/novelty_opt.py`, `src/tweaks.py`.
- **Weights / artifacts.** `models/submissions/sub_novelty_best.csv`, `sub_diff_heavy.csv`.
- **Results.** blend15_diff AUC 0.679, novelty 0.047, S 0.3631 (LB 0.36322: match to 4 decimals); nl15+diff 0.3613;
  diff_heavy 0.3554; blend_all 0.3548.
- **What we learned.** The local proxy was exact for components that never saw revealed labels. Raising the novel
  feature's weight costs more AUC than it gains: we needed genuinely new catches at 1% FPR.
- **Folder.** `experiments/E07_metric_reconstruction/`

#### E08 - Verbatim extraction attack

- **Why.** A signal orthogonal to loss (does the model regurgitate the file?) would target the novelty half.
- **Methodology.** StarCoder2-15b, prompt = first 192 tokens, greedy generation of 32 tokens; features: exact-match
  of the continuation and longest common prefix run; blended with the E03 winner.
- **Code / scripts.** `src/extract.py`, `src/extract_combine.py`.
- **Weights / artifacts.** `scores_extract_15b.csv` on Sonic (not synced).
- **Results.** Exact-match AUC 0.510; longest run 0.512; blend with E03 0.630 (worse than 0.679). Not submitted.
- **What we learned.** Membership here is training influence (lower loss), not extractable memorisation; members
  were seen about once or twice and code is high-entropy.
- **Folder.** `experiments/E08_verbatim_extraction/`

#### E09 - SERSEM-style entropy-weighted token scoring

- **Why.** Last year's winner (SERSEM) weighted informative tokens; try the logit part alone.
- **Methodology.** Weight each token's log-prob by the entropy of the predictive distribution at that position
  (`ew`, `ew2`, high-entropy Min-K) for 3b and 15b, plus entropy-weighted cross-scale differences; rank blends.
- **Code / scripts.** `src/sersem.py`, `src/sersem_combine.py`.
- **Weights / artifacts.** `models/submissions/sub_sersem_best.csv`.
- **Results.** CV AUC ~0.66; LB (honest) 0.3589 < 0.36322.
- **What we learned.** Logit weighting alone is weak; SERSEM's strength had to be in its activation probes (E10).
- **Folder.** `experiments/E09_sersem_entropy_weighting/`

### Phase 2 - Stage 1, activation probe (2026-09-05)

#### E10 - Linear probe on StarCoder2-15b activations (2,500 revealed rows)

- **Why.** Last year's competition report: SERSEM won with probes of intermediate activations (AUC 0.773) while
  loss/Min-K sat at ~0.59.
- **Methodology.** StarCoder2-15b (40 layers, hidden 6,144), fp16, `output_hidden_states=True`, first 512 tokens.
  Mean-pool token states at layers nL/4, nL/2, 3nL/4, nL = 10/20/30/40 -> 4 x 6,144 = 24,576 features.
  Train on the 2,500 revealed rows only; 5-fold stratified OOF (seed 0). Probes: StandardScaler + PCA128 + LR (C=1),
  PCA256 + LR (C=0.5), strong-L2 LR (C=0.005). The final model is refit on all 2,500 rows and scores all 5,000.
- **Code / scripts.** `src/act_extract.py`, `src/act_probe.py`.
- **Weights / artifacts.** Features `models/act_15b.npy` (+ `_meta.csv`). The probe weights were never saved; only
  its predictions `models/submissions/sub_probe_probe.csv` exist (later called the "novelty probe" / `nov`).
- **Results.** OOF AUC: PCA128+LR 0.715, PCA256+LR 0.721, strong-L2 LR **0.738**. LB **0.51733** (inflated: half of
  the LB rows are the probe's own training rows) - 1st place by a wide margin (next team 0.362).
- **What we learned.** Hidden states carry a membership signal orthogonal to loss; it lifted both halves of the
  metric (novelty ~0.30). This probe became the "high-novelty" component of every Stage-1 blend, which later turned
  out to be largely a leak (E17, E38: honestly cross-fitted it lowers S by ~0.02).
- **Folder.** `experiments/E10_activation_probe_15b/`

#### E11 - Probe tuning: scalar features and richer extraction

- **Why.** Check whether loss scalars or more layers/poolings improve the probe.
- **Methodology.** (a) Concatenate loss/entropy/cross-scale scalars (nl15, ew15, hi15, nl3, ew3, mink20, mink20pp)
  to the 24,576 activations, strong-L2 LR C=0.005, 5-fold OOF; C sweep and a C-ensemble. (b) 8 depths
  (0.15, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0 of nL), mean + last-token pooling (~98k features), LR C=0.005/0.002,
  PCA256+LR.
- **Code / scripts.** `src/probe_plus.py`, `src/act_extract2.py`, `src/probe2.py`.
- **Weights / artifacts.** `models/act2_15b.npy`.
- **Results.** (a) OOF 0.738 -> 0.741 (not submitted). (b) OOF 0.730-0.732 (best 0.7317), worse.
- **What we learned.** With 2,500 labelled rows extra dimensions overfit; the 4-layer mean pool was the optimum at
  that data size. The real constraint was labels, not features (E13).
- **Folder.** `experiments/E11_probe_tuning/`

#### E12 - Probes on StarCoder2 3b / 7b / 15b and their ensemble

- **Why.** Multiple Stack-trained sizes might give complementary probes.
- **Methodology.** Same extraction and strong-L2 LR on 3b and 7b; OOF ensembles.
- **Code / scripts.** `src/probe_ensemble.py`.
- **Weights / artifacts.** `models/act_3b.npy`, `models/act_7b.npy`.
- **Results.** OOF AUC: 15b 0.738, 7b 0.699, 3b 0.683, 15b+7b 0.727, 15b+7b+3b 0.719.
- **What we learned.** Smaller models are weaker and correlated with the 15b; ensembling dilutes.
- **Folder.** `experiments/E12_multisize_probe_ensemble/`

### Phase 3 - Stage 1, more labelled data (2026-09-05)

#### E13 - Probe trained on 20k train.csv rows, blended with the 2,500-row probe

- **Why.** We had ignored `train.csv` (49,040 labelled rows) and trained on 2,500 rows.
- **Methodology.** 15b activations (same 24,576 features) for the first 20k train rows. sklearn LR (C 0.01-1.0)
  and MLPs (`src/train_big.py`), then a GPU MLP (`src/train_gpu.py`): z-scored features, Linear(D,h) -> ReLU ->
  Dropout -> Linear(h,1) (or linear), AdamW lr 1e-3, BCE, early stopping on a 90/10 split of train. Rank blend
  with the E10 probe at new/old weights 0.35/0.65, 0.50/0.50, 0.60/0.40, 0.65/0.35.
- **Code / scripts.** `src/train_big.py`, `src/train_gpu.py`.
- **Weights / artifacts.** `models/act_train_15b.npy`; CSVs `models/submissions/sub_gpuprobe.csv`, `sub_bigprobe.csv`,
  `sub_blend_*.csv`, `sub_bw_*.csv`.
- **Results.** val AUC 0.843 (above SERSEM's 0.773). LB pure 0.5085 (honest). Blends (inflated): 0.35/0.65 0.5875,
  0.50/0.50 0.5967, 0.65/0.35 0.5988, **0.60/0.40 0.59966**.
- **What we learned.** The AUC/novelty tension: the data-rich probe has high AUC but its top 1% overlaps the
  reference attacks, so alone it scores lower; blending with a different probe fixes that. (In hindsight part of
  the "novelty" was leakage from the revealed rows.)
- **Folder.** `experiments/E13_probe_20k_train/`

#### E14 - Probe trained on all 49,040 train.csv rows

- **Why.** More data kept lifting AUC.
- **Methodology.** Activations for all 49,040 train rows; MLP Linear(24576,1024) -> ReLU -> Dropout 0.4 ->
  Linear(1024,1), AdamW lr 1e-3, wd 1e-4, BCE, batch 4096, early stop on a 92/8 split, seed 0. Rank blend with the
  E10 probe at w = 0.50/0.55/0.60/0.65. `src/save_probe.py` refits 40 epochs on all rows and saves the probe.
- **Code / scripts.** `src/train_full.py`, `src/save_probe.py`.
- **Weights / artifacts.** `models/act_trainfull_15b.npy`, `models/probe_49k_15b.pt`; CSVs
  `models/submissions/sub_full_pure.csv`, `sub_full_w50..w65.csv`.
- **Results.** val AUC 0.8698 (2.5k 0.738 -> 20k 0.843 -> 49k 0.870). LB pure 0.5540 (honest). Blends (inflated):
  w50 0.6343, **w60 0.63496**, w65 0.6295.
- **What we learned.** Labels were the biggest lever so far. The remaining lever was adapting the backbone (E15).
- **Folder.** `experiments/E14_probe_49k_train/`

### Phase 4 - Stage 1, fine-tuning the backbone (2026-09-05/06)

#### E15 - QLoRA fine-tune of StarCoder2-15b as a membership classifier (rank 16)

- **Why.** End-to-end training of the backbone on 49k labels should beat a probe on frozen features.
- **Methodology.** `AutoModelForSequenceClassification` (2 labels) on StarCoder2-15b, 4-bit NF4 (bitsandbytes,
  fp16 compute). peft LoRA r = 16, alpha = 32, dropout 0.05, targets q/k/v/o_proj, `modules_to_save=["score"]`.
  Train on all 49,040 train rows, 512 tokens, batch 4 x grad-accum 4 = 16, lr 5e-5, max_grad_norm 1.0, fp16,
  1 epoch = 3,065 steps; eval every 500 steps on the 2,500 revealed rows (checkpoint selection only);
  `save_total_limit=3`. Then rank blends of the classifier with the 0.635 blend, w = 0.10 ... 0.90.
- **Code / scripts.** `src/finetune_lora.py`, `src/blend_ft_clf.py`, `scripts/wait_ft.sh`.
- **Weights / artifacts.** `models/ft/checkpoint-{2500,3000,3065}/` (full, resumable), `models/ft/ft_adapter/`
  (= 3065), `models/ft_checkpoint-500/`; steps 1000-2000 were rotated away by `save_total_limit=3` (eval AUCs
  survive in `trainer_state.json`, copied). CSVs `models/submissions/sub_finetune.csv`, `sub_clf_*.csv`.
- **Results.** Eval AUC by step: 500 0.6955, 1000 0.7719, 1500 0.8098, 2000 0.8232, 2500 0.8374, 3000 0.8409,
  3065 0.8410. LB classifier alone 0.4971 (honest). Blend LB rose to 0.6480 at w 0.40 and peaked at **0.65102** at
  w 0.39 (inflated); w 0.70 0.5829, w 0.90 0.5242.
- **What we learned.** The fine-tuned model is a strong component but needs the right weight. The bigger gain was
  to probe its hidden states (E16). Loss of checkpoints led to the rule "keep every checkpoint, sync it locally".
- **Folder.** `experiments/E15_qlora_classifier_r16/`

### Phase 5 - Stage 1, probe on the fine-tuned backbone and feature fusion (2026-09-06)

#### E16 - Probe on the fine-tuned backbone (ft2)

- **Why.** The fine-tuned backbone's representations may be better probe features than the frozen ones.
- **Methodology.** Load the E15 adapter (first ckpt-500 on 20k rows, then ckpt-2500 on all 49k, chunked with
  `--start/--end`), extract mean-pooled hidden states at 4 depths (24,576 features), same MLP as E14 (1024 hidden,
  dropout 0.4, AdamW 1e-3, wd 1e-4, 90/10 early stop). Blend with the E10 probe at w 0.50-0.70.
- **Code / scripts.** `src/extract_ft.py`, `src/train_ft_probe.py` (ckpt-500), `src/train_ft_probe2.py` (49k),
  `scripts/run_ft2.sh`.
- **Weights / artifacts.** Features `models/ftact_val.npy`, `models/ftact_train.npy` (ckpt-500),
  `models/ftact2_val.npy` + `ftact2_train_{0..3}.npy` (ckpt-2500); probe `models/ftprobe2.pt`. CSVs
  `models/submissions/sub_ftprobe_pure.csv`, `sub_ft2_pure.csv`, `sub_ft2_nov60.csv`.
- **Results.** val AUC: ckpt-500 / 20k probe 0.8467; **ft2 (ckpt-2500, 49k) 0.8943**, TPR@1% 0.3339. LB ft2 + novelty
  blend w 0.60 **0.68402** (inflated).
- **What we learned.** Probing the fine-tuned backbone beats both the frozen probe and the classifier head.
- **Folder.** `experiments/E16_ft2_backbone_probe/`

#### E17 - Frozen + fine-tuned feature fusion probe and blend grid (LB 0.70119)

- **Why.** Score-level blending can only reweight two opinions; concatenating features lets one probe use the
  disagreement between frozen and fine-tuned states.
- **Methodology.** Concatenate frozen 15b (24,576) and ft2 (24,576) features -> 49,152 dims (float16, filled
  chunk-wise), same MLP, all 49k rows. Then a grid over `final = b * [m * rank(ft2) + (1-m) * rank(fusion)] +
  (1-b) * rank(novelty probe)`.
- **Code / scripts.** `src/train_fusion_probe.py`, `src/blend_local.py` (stdlib rank blending).
- **Weights / artifacts.** `models/probe_fusion.pt`; CSVs `models/submissions/sub_fus_pure.csv`,
  `sub_fus_nov58.csv`, root `sub_f_b68_m22.csv` (the 0.70119 file).
- **Results.** fusion val AUC 0.8924 (TPR 0.2947). LB (all inflated): fusion + novelty w 0.58 0.68894;
  (ft2+fusion avg) + novelty b 0.64 0.69034; b 0.66 / m 0.30 0.69697; b 0.67 / m 0.20 0.69904;
  **b 0.68 / m 0.22 0.70119**: `0.68 * [0.22 rank(ft2) + 0.78 rank(fusion)] + 0.32 rank(nov)`.
- **What we learned.** (1) val AUC mis-ranks components: fusion had lower val AUC than ft2 (0.8924 vs 0.8943) but a
  higher LB alone and carried 78% of the driver. (2) The local novelty proxy leaks: the novelty probe was trained
  on the revealed rows and reads AUC 1.000 there, so its weight can only be tuned on the LB. This is why later local
  numbers for Stage-1 blends were unusable.
- **Folder.** `experiments/E17_fusion_probe_blend/`

#### E18 - Searched blends, anti-reference penalty and other negatives

- **Why.** Try to optimise blend weights against a leak-free proxy and push the top 1% away from the reference
  attacks (novelty).
- **Methodology.** Coordinate-ascent weight search over components on proxy S (both halves), allowing negative
  weights on reference attacks; split-half validation (fit on half the revealed rows, score the other half).
  Variants: anti-reference penalty at 5/10/20%; a 4th component (ckpt-500 ft-probe); w50/w65 bases; negative weight
  on the 20k probe.
- **Code / scripts.** `src/ensemble_search.py`.
- **Weights / artifacts.** CSVs `models/submissions/sub_ens_*.csv`.
- **Results.** Search: fit 0.6648 / held-out 0.5802, below ft2 alone (0.6056); all 24 searched candidates scored
  under the then-best on the LB. Anti-reference best LB 0.64706. 4th component 0.632-0.634. w50/w65 bases 0.6418 /
  0.6463. Negative weight on the 20k probe: better locally, not on the LB. (LB values inflated; they contain the
  novelty probe.)
- **What we learned.** Weight search on 2,500 rows overfits the top-1% region; trust the held-out half. This
  lesson returned in Stage 2 (E68).
- **Folder.** `experiments/E18_ensemble_search_negatives/`

### Phase 6 - Stage 2 awareness (2026-09-06 to 09-09)

#### E19 - Mellum-4B transfer test

- **Why.** The task page says Stage 2 re-runs the notebook against an undisclosed model. Does the signal survive a
  model-family swap?
- **Methodology.** `JetBrains/Mellum-4b-base` (llama architecture, 30 layers, hidden 3,072, vocab 98,304), fp16,
  shape-agnostic extractor (depths as fractions of `num_hidden_layers`) -> 12,288 features for validation and all
  49k train rows; same MLP probe (1024 hidden, dropout 0.4), StarCoder2 labels.
- **Code / scripts.** `src/extract_any.py`, `src/probe_mellum.py`, `scripts/run_mellum.sh`.
- **Weights / artifacts.** `models/mel_val.npy`, `models/mel_train_{0..3}.npy`, `models/probe_mellum.pt`;
  `models/submissions/sub_mellum_pure.csv`.
- **Results.** val AUC **0.8501** (frozen 15b: 0.8698); full 54k extraction ~23 min. LB alone 0.53314 (honest,
  submitted 2026-10-05 as a diagnostic).
- **What we learned.** The signal transfers across families with ~0.02 AUC loss. Caveat noted then: this cannot
  separate "shared training corpus" from "members and non-members differ in distribution, so any code model
  separates them". The second reading became the central Stage-2 concern after the 2026-10-28 ruling (E53).
- **Folder.** `experiments/E19_mellum_transfer/`

#### E20 - First shape-agnostic Stage-2 notebook (runtime frozen probe)

- **Why.** Stage 2 needs a notebook that loads the model from a fixed path and assumes nothing about its shape.
- **Methodology.** `resolve_model_path()` discovers the attached model (env vars, then any Kaggle input dir with a
  `config.json`); depths as fractions of `num_hidden_layers`; width from `hidden_size`; probes trained at run time
  on train.csv (+ blend). v2 added `gpu_sanity()` (tiny matmul, falls back fp16 -> fp32 -> CPU).
- **Code / scripts.** `src/stage2_pipeline.py`, `src/stage2_main.py`, `src/run_notebook.py`,
  `notebooks/stage2-submission.ipynb`; Kaggle kernel `aifahim/poisoned-chalice-stage-2` (private).
- **Weights / artifacts.** None shipped (runtime training).
- **Results.** Validated on Sonic at full scale (49k + 5k) with the 3b fallback: rich probe holdout AUC 0.8489.
  Kaggle v1 failed: `CUDA error: no kernel image is available for execution on the device` (log
  `docs/kaggle_stage2_run1.log`). LB: none.
- **What we learned.** Shape-agnostic loading works on starcoder2 (40 x 6,144), llama/Mellum (30 x 3,072) and
  Qwen2 (64 x 5,120). The Stage-1 tuned probes are dimension-locked to the 15b and cannot be shipped for an unknown
  target. Rebuilt in E38-E41.
- **Folder.** `experiments/E20_stage2_notebook_v0/`

### Phase 7 - Stage 1, multi-model ensemble (2026-09-07 to 09-10)

#### E21 - 2,048-token coverage with mean / max / std / last pooling

- **Why.** At 512 tokens we saw about 21% of all tokens (the median file is 607 tokens; 55% exceed 512).
- **Methodology.** Frozen 15b, up to 4 x 512-token windows (2,048 tokens, ~80% coverage); per layer (4 relative
  depths) four poolings saved separately: mean, max, std, last token. Same MLP probe on 49k rows. Control: `mean`
  only at 2,048 (isolates coverage from pooling).
- **Code / scripts.** `src/extract_rich.py`, `src/ablate_rich.py`.
- **Weights / artifacts.** Rich features on Sonic scratch (up to 49k x 98k float16, ~9.6 GB per matrix; not synced);
  probes `models/probe_rich_{all,last,mean,meanmax,mms}.pt`; CSVs `models/submissions/sub_rich_*.csv`.
- **Results.** mean @2,048 val AUC 0.8598 vs 0.8698 @512; adding max recovered +0.011 (mean+max 0.8711). LB: not
  recorded.
- **What we learned.** Coverage carries signal but plain averaging washes it out. This motivated token
  *selection* (E28).
- **Folder.** `experiments/E21_rich_2048_pooling/`

#### E22 - Novelty-weighted and TPR@1%-targeted probe objectives

- **Why.** Half the metric is decided in the top 1%; every probe so far minimised BCE and early-stopped on AUC.
- **Methodology.** (a) Per-sample weights `w_i = 1 - k_i/N` on members (k_i from loss / Min-K / Min-K++ of SC2-3b on
  train.csv, computed by `src/ref_scores.py`), frozen 15b features, same MLP. (b) Early stopping on TPR@1%FPR, plus
  a pairwise hinge between positives and the hardest `topq` negatives in each batch (weight `lam`; `lam=0` isolates
  the early-stopping change).
- **Code / scripts.** `src/train_novelty_probe.py`, `src/train_tpr_probe.py`, `src/ref_scores.py`.
- **Weights / artifacts.** `models/probe_novelty_trained.pt`, `models/probe_tpr_*.pt`; CSVs
  `models/submissions/sub_novtrained.csv`, `sub_tpr_*.csv`.
- **Results.** (a) No change: 97% of members are caught by no reference attack, so w_i ~ 1 and the weighting is a
  no-op. (b) TPR@1% 0.2922 vs 0.3396 on a 4.9k holdout: the 1%-FPR threshold rests on ~25 negatives, so selecting on
  it fits noise. LB: not recorded.
- **What we learned.** TPR@1%FPR has a ~0.05 seed-to-seed swing (two runs of an identical recipe gave 0.2629 and
  0.3118); differences below ~0.05 are not evidence.
- **Folder.** `experiments/E22_novelty_and_tpr_objectives/`

#### E23 - Experiments A/B/C: valtrain, 5-seed ensemble, 15b + Mellum feature fusion

- **Why.** (A) The 2,500-row probe held a 32-40% blend share since LB 0.600, possibly because it is the only
  component trained on the test distribution. (B) Seed averaging reduces variance in the top 1%. (C) Feature-level
  fusion of two different model families might add disagreement signal.
- **Methodology.** All on ft2 features unless noted, same MLP. A: train on 49k + half of the revealed rows, score
  the other half (honest estimate); refit on 49k + all 2,500 for the submission. B: 5 seeds of the ft2 recipe,
  averaged. C: frozen 15b (24,576) concatenated with Mellum-4B (12,288) features.
- **Code / scripts.** `src/exp_valtrain.py`, `src/exp_seeds.py`, `src/exp_xmodel.py`.
- **Weights / artifacts.** `models/probe_valtrain.pt`, `models/probe_seeds5.pt`, `models/probe_xmodel.pt`; CSVs
  `models/submissions/sub_valtrain.csv`, `sub_seeds5.csv`, `sub_xmodel.csv`.
- **Results.** val AUC / TPR@1%: A 0.8842 / 0.2724 (held-out half); B **0.8996** / 0.3224; C 0.8818 / 0.2220.
  LB when added alone to the 0.70119 blend (inflated): A 0.70146, B 0.70111. Together at ~15% each: 0.70456
  (inflated).
- **What we learned.** ft2's TPR 0.3396 sat above the 5-seed mean of 0.3033 of the identical recipe: our benchmark
  had been a lucky seed. A component can be null alone and useful in a mix. `valtrain` reads AUC 0.9729 on its own
  training rows, so like `nov` it was excluded from all local scoring.
- **Folder.** `experiments/E23_valtrain_seeds_xmodel/`

#### E24 - Frozen Qwen2.5-Coder-32B and DeepSeek-Coder-33B probes

- **Why.** Replacement-driver test: can a larger, non-Stack model beat the fine-tuned 15b probe (0.8943)?
- **Methodology.** 4-bit loading, mean pools at 4 relative depths: Qwen (64 layers, hidden 5,120 -> 20,480 dims);
  DeepSeek-33B (rows with non-finite activations counted). Same MLP probe on 49k train rows.
- **Code / scripts.** `src/probe_qwen.py`, `src/probe_deepseek.py` (extraction via `src/extract_any.py`).
- **Weights / artifacts.** `models/qw_val.npy`, `models/qw_train_{0,1}.npy`, `models/probe_qwen.pt`; DeepSeek features
  on Sonic scratch. CSVs `models/submissions/sub_qwen_pure.csv`, `sub_deepseek_pure.csv`.
- **Results.** Qwen-32B val AUC 0.8935, TPR 0.2351. DeepSeek-33B 0.8883, TPR 0.2792; NaN activations on ~0.5% of
  inputs in 4-bit. LB alone (honest, 2026-10-05 diagnostics): Qwen 0.57016, DeepSeek 0.57171. As additions to the
  Phase-8 blend: Qwen 0.724, DeepSeek 0.696 (CHANGELOG; the submission report lists "Mellum-4B / DeepSeek-33B as
  blend additions 0.693 / 0.724" - the two sources disagree on the labels).
- **What we learned.** A frozen 32B matches a fine-tuned 15b on AUC (scale substitutes for fine-tuning on average
  ranking) but has the worst TPR@1%. Correlation with the driver (r = 0.845) predicted duplication, not usefulness:
  Qwen earned weight 1.0 in the re-fitted ensemble (E25).
- **Folder.** `experiments/E24_frozen_qwen_deepseek_probes/`

#### E25 - Weighted multi-model ensemble (LB 0.70918)

- **Why.** Judge components inside a re-fitted ensemble rather than against a fixed driver.
- **Methodology.** Leak-free local proxy `1/2 (AUC + TPR@1%FPR)` on the revealed rows over components trained only
  on train.csv (`nov` and `valtrain` excluded); coordinate search with split-half validation. Then LB sweeps of the
  valtrain share q and the driver/novelty weight b:
  `ensemble = rank-avg(ft2*1.0 + qwen*1.0 + mellum*0.5 + seeds5*0.3 + fusion*0.1)`;
  `final = b * [(1-q) rank(ensemble) + q rank(valtrain)] + (1-b) rank(nov)`.
- **Code / scripts.** `src/ens_multimodel.py`.
- **Weights / artifacts.** Root CSVs `sub_em_v25_b65.csv` (0.70489), `sub_k_q35_b64.csv` (0.70918), `sub_g_b67.csv`,
  `sub_ab_b68.csv`; sweep table `docs/analysis/weight_sweeps.csv` (in E00).
- **Results.** Proxy: fit half 0.6611, held-out 0.6351 (ft2 alone 0.6249). LB (all inflated): ensemble + novelty
  without valtrain 0.69549; + valtrain q 0.25, b 0.65 0.70489; **q 0.35, b 0.64 0.70918**. At b = 0.64 the q curve
  is unimodal: 0.32 0.70724, 0.33 0.70830, 0.34 0.70901, 0.35 0.70918, 0.36 0.70826, 0.37 0.70646.
- **What we learned.** Several components that lose alone (Qwen, Mellum, seeds5) help in a re-fitted mix. Always
  wait for pending submissions: twice the winner was the last file to score.
- **Folder.** `experiments/E25_weighted_multimodel_ensemble/`

### Phase 8 - Stage 1, retrained backbone and selective pooling (2026-09-10 to 09-12)

#### E26 - Retrained backbone: QLoRA rank 64 + MLP targets (ft3, ft4, ft6)

- **Why.** E15 plateaued (+0.0001 in the last 65 steps), so the schedule was saturated; test capacity.
- **Methodology.** StarCoder2-15b, 4-bit, LoRA r = 64, alpha = 128 (2r), dropout 0.05, targets q/k/v/o_proj +
  c_fc + c_proj (MLP), score head trainable; batch 4 x 4 = 16, lr 5e-5, fp16, 2 epochs = 6,130 steps, eval and save
  every 1,000 steps, all checkpoints kept. Probes (same MLP, 49k rows) on mean-pooled 4-depth states of
  ckpt-3000 (ft3), ckpt-4000 (ft4) and the final checkpoint (ft6). ft3 swapped in for ft2 in the E25 recipe, then a
  valtrain-share sweep.
- **Code / scripts.** `src/finetune_lora2.py`, `src/train_ft3_probe.py`, `src/train_ft4_probe.py`,
  `src/train_ft6_probe.py`; extraction `src/extract_ft.py`.
- **Weights / artifacts.** Checkpoints `models/ft2_out/checkpoint-{1000..6130}/` (this run's output dir is named
  `ft2_out`), adapters `models/ft2_adapter/`, `models/ft3_adapter/`; features `models/ft3act_*`, `ft4act_*`,
  `ft6act_*`; probe `models/probe_ft3.pt`; CSVs `models/submissions/sub_finetune2.csv`, `sub_ft3_pure.csv`,
  `sub_ft4_pure.csv`, `sub_ft6_pure.csv`.
- **Results.** Eval AUC by step (2,500 revealed rows): 1000 0.8329, 2000 0.8726, 3000 0.8963, 4000 0.9041,
  5000 0.9125, 6000 0.9131, 6130 **0.9133** (rank 16 run: 0.8410). Probe val AUC / TPR: ft3 0.9094 / 0.2629;
  ft4 0.9113 / 0.2988; ft6 0.9090. LB (inflated): ft3 swap **0.73248**; + valtrain q 0.25, b 0.66 **0.73440**; ft4 as
  driver 0.73383; ft6 lost.
- **What we learned.** LoRA capacity was the lever, worth ~3x what epochs were. Later checkpoints improved the
  classifier head, not the representations the probe reads. ft3 had the worst local proxy of the fine-tuned probes
  (0.5861 vs ft2 0.6141) yet gave the largest LB jump (+0.023): the local proxy does not predict driver choice.
- **Folder.** `experiments/E26_ft3_retrained_backbone/`

#### E27 - Rank-128 rsLoRA fine-tune (invalid configuration)

- **Why.** If capacity is the lever, rank 128 with rsLoRA (scale alpha/sqrt(r) instead of alpha/r) should deliver
  more.
- **Methodology.** As E26 but r = 128, `lora_alpha = 2r = 256`, `use_rslora=True`, 1 epoch (3,065 steps).
- **Code / scripts.** `src/finetune_lora3.py`.
- **Weights / artifacts.** `models/ft3_out/checkpoint-{1000,2000,3000,3065}/` (note: this run's dir is named
  `ft3_out`); `models/submissions/sub_finetune3.csv`.
- **Results.** Eval AUC 1000 0.5547, 2000 0.5741, 3000 0.5794, 3065 0.5800.
- **What we learned.** Configuration error: with rsLoRA, alpha = 2r gives alpha/sqrt(r) = 256/11.3 ~ 22.6 instead of
  2, ~11x too large. rsLoRA is untested, not disproven.
- **Folder.** `experiments/E27_rslora_r128_invalid/`

#### E28 - Selective (Min-K%) pooling of activations (LB 0.73741)

- **Why.** Min-K% says membership signal concentrates in low-confidence tokens ("What Hard Tokens Reveal",
  arXiv 2601.20885); it had only been applied to loss. E21 showed that averaging 2,048 tokens destroys signal.
- **Methodology.** Rank-64 backbone (checkpoint-5000 of the E26 run), 2,048-token window, 4 relative depths
  (0.25/0.5/0.75/1.0). Per file, align hidden state at position t with the surprisal of token t (drop position 0).
  Poolings: `mean` (all tokens), `mink20` (mean over the 20% lowest-probability tokens), `maxk20` (20% highest, the
  converse), surprisal-weighted, max. Same MLP, same 49k rows. Then `sel = mean+mink20` added to the ensemble:
  `ens = rank-avg(ft3*1.0 + sel*0.35 + qwen*1.0 + mellum*0.5 + seeds5*0.3 + fusion*0.1)`;
  `final = 0.66 * [0.78 ens + 0.22 rank(valtrain)] + 0.34 rank(nov)`.
- **Code / scripts.** `src/extract_select.py`, `src/ablate_select.py`.
- **Weights / artifacts.** Selection features `sel_train_{0,1}.npy` on Sonic scratch (not synced); CSVs
  `models/submissions/sub_sel_mink20.csv`, `sub_sel_meanmink.csv`, root `sub_y1_s35_q22.csv` (the 0.73741 file).
- **Results.** val AUC / TPR@1%: mean 0.9079 / 0.2727; **mink20 0.9096 / 0.3069**; maxk20 0.8826 / 0.2416;
  **mean+mink20 0.9120 / 0.3339**. LB (inflated): **0.73741** (s 0.35, q 0.22, b 0.66); q bracketed 0.20 0.73712,
  0.22 0.73741, 0.25 0.73620; sel weight flat 0.10-0.35 (0.73571-0.73741). LB of `sel` alone: 0.63641 (honest,
  2026-10-05 diagnostic).
- **What we learned.** The converse arm being worst is the asymmetry the hypothesis predicts; the gain landed in
  TPR@1%, the bottleneck. The same `mink` pool became a standard pool in the Stage-2 feature extractor
  (`src/s2_extract.py`).
- **Folder.** `experiments/E28_selective_pooling/`

#### E29 - Probe hyper-parameter sweep on ft3 features

- **Why.** Every probe used hidden 1024, dropout 0.4, lr 1e-3, one hidden layer, inherited from the first run.
- **Methodology.** 24 configurations over hidden size, dropout, lr and depth (AUC and TPR@1% reported); best config
  seed-ensembled (5 seeds).
- **Code / scripts.** `src/tune_probe.py`.
- **Weights / artifacts.** `models/submissions/sub_ft3tuned.csv`.
- **Results.** Best: val AUC 0.9110, TPR 0.2898. LB as driver 0.73306 (inflated), below ft3's 0.73440.
- **What we learned.** Probe architecture was not the bottleneck; no transfer to the LB.
- **Folder.** `experiments/E29_probe_hparam_sweep/`

#### E30 - +300k FSE-2026 rows as extra training data

- **Why.** Data volume produced every step change (E13-E14) and was still rising. FSE-2026 (last year's edition) has
  652k labelled rows, ungated.
- **Methodology.** Labels checked compatible (212/212 agreement on overlapping files); every row overlapping our
  train or validation removed; ft3 backbone features for our 49k + 300k FSE rows; same probe; control arm on our 49k.
- **Code / scripts.** `src/train_bigdata_probe.py`; FSE preparation `models/sonic_mia_s2r/fse.py`, `fse_clean.py`,
  `overlap.py`.
- **Weights / artifacts.** Cleaned pool `models/s2r/fse_clean.parquet` (not copied); `models/submissions/sub_bigdata.csv`.
- **Results.** Combined 349k: val AUC 0.8075, TPR 0.2188 vs our-49k control 0.9068 / 0.3118: -0.099 AUC, -0.093 TPR.
- **What we learned.** Cross-edition distribution shift: FSE files average 3,195 chars vs our 6,588, member rate
  0.316 vs 0.500, and at 300k rows it was 86% of training. Data lever closed for supervised training. (The FSE pool
  was reused in Stage 2 only as unlabelled text for distillation, E60.)
- **Folder.** `experiments/E30_fse2026_extra_data/`

#### E31 - Rank-region (top-slice) blending

- **Why.** TPR@1%FPR reads only the top 1%; decide the top slice with a novelty-heavy view and the body with the
  AUC-optimal blend.
- **Methodology.** Post-processing of the 0.73741 recipe: top-k slice (k 1-10%) ranked by a novelty-heavy blend
  (z2_k*, z3_k*_e*), plus q extension below 0.22 (z1_q*). Script not saved in the repo (filenames and
  descriptions in `docs/analysis/submissions.csv`).
- **Code / scripts.** Not recorded.
- **Weights / artifacts.** Root CSVs `sub_z1_q*.csv`, `sub_z2_k*.csv`, `sub_z3_*.csv`.
- **Results.** LB (inflated): z2_k1..k3 0.73741 (identical to baseline), z2_k5 0.7374; z3 0.63903-0.70667; z1_q12-q20
  0.72926-0.73712.
- **What we learned.** The AUC-optimal and the novelty-heavy rankings select an identical top 1% (50/50 overlap), so
  region-specific weights and every other top-k post-processing trick are no-ops.
- **Folder.** `experiments/E31_rank_region_blending/`

### Phase 9 - Stage 1, fine-tuned foreign backbones (2026-09-12 to 10-09)

Documentation for this phase is thin: the scripts survive in `models/sonic_mia_src/` (Sonic code backup), the
checkpoints in `models/`, and the leaderboard numbers in the Kaggle listing from 2026-10-05 (earlier submissions of
this phase, about 2026-09-13 to 10-04, are outside the API's 200-row window and their scores are not recorded).

#### E32 - QLoRA fine-tune of Qwen2.5-Coder-32B and a probe on it (qwft, qw3)

- **Why.** Fine-tuning beat size on the 15b (0.9094 vs frozen Qwen 0.8935), and frozen Qwen beat the frozen 15b
  despite not sharing the corpus: fine-tuning a 32B combines both.
- **Methodology.** `Qwen/Qwen2.5-Coder-32B`, 4-bit NF4 (fp16 compute), `prepare_model_for_kbit_training`, LoRA r = 64,
  alpha = 128, dropout 0.05 on q/k/v/o + gate/up/down_proj, score head trainable; 49,040 train rows, 512 tokens,
  batch 4 x 4, lr 5e-5, fp16, 1 epoch = 3,065 steps, eval/save every 500 steps (eval = revealed rows). Probe qw3:
  same MLP on 4-depth mean pools of the fine-tuned backbone, all 49k rows; `qw3_seedavg.py`: 10 seeds averaged.
- **Code / scripts.** `src/finetune_qwen.py`, `src/train_qw3_probe.py`, `models/sonic_mia_src/qw3_seedavg.py`.
- **Weights / artifacts.** `models/qwft/checkpoint-{500..3065}/` + `models/qwft/qwft_adapter/` (45 GB);
  features `models/qw3act_val.npy`, `qw3act_train_{0,1}.npy`; probe `models/probe_qw3.pt`. CSVs
  `models/submissions/sub_finetune_qwen.csv`, `sub_qw3_pure.csv`, `sub_qw3_seedavg.csv`.
- **Results.** Eval AUC by step: 500 0.8160, 1000 0.8627, 1500 0.8881, 2000 0.9048, 2500 0.9163, 3000 0.9215,
  3065 **0.9217**. qw3 probe: AUC 0.9302, TPR@1% 0.4033 (from the `qwctx_probe.py` docstring). LB alone (honest,
  2026-10-05 diagnostics): qw3 probe 0.64776, Qwen classifier 0.65379. Seed-average LB: not recorded.
- **What we learned.** The strongest single components of Stage 1 came from fine-tuning a large foreign model -
  which Rule 5.d (2026-10-01) later made unusable as a Stage-2 signal on its own.
- **Folder.** `experiments/E32_qwen32b_finetune_probe/`

#### E33 - Context length 512 vs 2,048 vs 4,096 on the Qwen fine-tune

- **Why.** Every fine-tune and extraction had truncated at 512 tokens.
- **Methodology.** Same qwft adapter, activations at 512 and 2,048 tokens on the same first 14k train rows (row-count
  matched), same probe recipe; single seed (`cmp_ctx.py`) then 5 paired seeds (`cmp_ctx_seeds.py`). 4,096 vs 2,048
  on 8k rows, 5 seeds (`cmp_4k.py`). Full 49k probe at 2,048 (`qwctx_probe.py`). A fine-tune at 2,048 tokens
  (`finetune_qwen_long.py`: same rank/targets, batch 1 x 16, gradient checkpointing, 4-bit with double quant).
- **Code / scripts.** `models/sonic_mia_src/cmp_ctx.py`, `cmp_ctx_seeds.py`, `cmp_4k.py`, `qwctx_probe.py`,
  `finetune_qwen_long.py`.
- **Weights / artifacts.** `models/qwctx_val.npy`, `qwctx_train{0,1,2}.npy`; `models/qwl2048_out/checkpoint-*`,
  `models/qwl2048_adapter/`; CSVs `models/submissions/sub_qwctx_pure.csv`, `sub_finetune_qwl2048.csv`.
- **Results.** 2,048 beat 512 by AUC +0.0074 (se 0.0007) and proxy +0.029 over 5 seeds; the single-seed run gave the
  wrong sign on TPR (-0.0253 vs +0.0506 over 5 seeds). 4,096 vs 2,048: not recorded. qwctx probe LB alone 0.66654
  (honest, best single Stage-1 component on the LB). 2,048-token fine-tune eval AUC by step: 500 0.8476 ...
  3000 0.9313, 3065 **0.9314** (vs 0.9217 at 512). Its LB alone: not recorded (used in the c-series blends, E36).
- **What we learned.** With a fine-tuned backbone, longer context helps (unlike loss attacks, E05). Single-seed TPR
  comparisons can have the wrong sign.
- **Folder.** `experiments/E33_context_length_qwen/`

#### E34 - Low-FPR tail loss on qw3 features

- **Why.** S_novelty ~ 0.987 x TPR@1%FPR, yet all probes optimise BCE (average separation).
- **Methodology.** BCE + margin ranking term between each positive and the hardest alpha-fraction of negatives in
  the batch (partial-AUC surrogate over [0, alpha] FPR); alpha 0.01-0.05, lam 0.5-2, margin 1. Then a 4-arm paired
  test over 5 seeds (BCE/tail x AUC-/TPR-selection).
- **Code / scripts.** `models/sonic_mia_src/probe_tail.py`, `tail_ms.py`.
- **Weights / artifacts.** CSVs `models/submissions/sub_tail_*.csv`.
- **Results.** Single-seed sweep: BCE with TPR-selection proxy 0.6481 vs qw3's 0.6667 (selection on TPR hurts by
  ~0.019); lam = 2 0.6762, partly undoing that. The multi-seed 4-arm outcome: not recorded. LB: not recorded.
- **What we learned.** Consistent with E22: objective changes aimed at the tail did not give a reliable gain.
- **Folder.** `experiments/E34_tail_objective_qw3/`

#### E35 - Full fine-tune of Qwen3.5-4B

- **Why.** Full fine-tuning moves every weight, not ~1% of them; 4B was the largest newest-generation model that
  fits (~10 bytes/param with 8-bit Adam).
- **Methodology.** `Qwen/Qwen3.5-4B` as a sequence classifier, bf16, lr 1e-5 (5e-5 diverged), `adamw_bnb_8bit`,
  gradient checkpointing, batch 2 x accum 8 = 16, 512 tokens, 1 epoch = 3,065 steps, eval every 500.
- **Code / scripts.** `models/sonic_mia_src/finetune_full.py`.
- **Weights / artifacts.** `models/full4b_out/checkpoint-{500..3065}/` (21 GB each incl. optimizer),
  `models/full4b_model/`; `models/submissions/sub_finetune_full4b.csv`.
- **Results.** Eval AUC: 500 0.744, 1000 0.8084, 1500 0.8488, 2000 0.866, 2500 0.8687, 3000 0.8688, 3065 0.8688.
  LB alone 0.56288 (honest).
- **What we learned.** Below the LoRA fine-tunes of larger models; used only as a small blend component (x4 series,
  E36).
- **Folder.** `experiments/E35_qwen35_4b_full_finetune/`

#### E36 - Final Stage-1 ensembles with fine-tuned foreign backbones (LB 0.77961)

- **Why.** Add strong, decorrelated fine-tuned backbones to the 0.73741 ensemble.
- **Methodology.** Rank blends of the E28 recipe with: qw3 / qwctx / full4b (x4, 2026-10-05), DeepSeek and other
  diverse architectures (y1-y4), a CodeLlama-34B fine-tune (`sub_finetune_cl34.csv`; z1_cl*, z2_cl*), then "4 new
  fine-tuned backbones" (b1-b5: DeepSeek fine-tune `dsft`, Qwen 2,048-token `qwl`, StarCoder2 fine-tune `sc2`,
  CodeLlama) and "dsft + qwl without sc2" (c1-c4). The fine-tune configs of cl34 / dsft / sc2 and the blend script of
  this phase are not recorded in the repo; filenames encode the weights (e.g. `cl05` = CodeLlama share 0.05,
  `ql10` = qwl share 0.10).
- **Code / scripts.** Not recorded (probably `finetune_qwen.py --model ...` and an ad hoc blend script).
- **Weights / artifacts.** CSVs `models/submissions/sub_finetune_cl34.csv`, `sub_finetune_dsft.csv`,
  `sub_finetune_sc2.csv`; root blends `sub_x*`, `sub_y*`, `sub_z1_cl*`, `sub_z2_cl*`, `sub_b*`, `sub_c*`.
  Adapters for these three fine-tunes: not found locally.
- **Results.** LB (all inflated: every blend keeps the `nov` and `valtrain` components): x4 0.74745-0.75700;
  y1_ds05 0.75786; y3/y4 0.74770-0.75399; z1_cl02 0.77740, z2_cl05_c40 0.77619; **b2_ql10 0.77961** (best Stage-1
  LB); c2_ql12 0.77954. Diagnostics (honest, alone): DeepSeek probe 0.57171, Qwen probe 0.57016, qw3 0.64776,
  qwctx 0.66654, Qwen classifier 0.65379, full4b 0.56288, Mellum 0.53314, sel 0.63641.
- **What we learned.** By 2026-10-09 the best Stage-1 file was "entirely foreign-model classifiers
  (Qwen/CodeLlama/DeepSeek)" (`tgt_probe.py` docstring). Under Rule 5.d none of it is a valid Stage-2 signal by
  itself. E44 later showed its hidden-half skill exceeded the target-only notebook's (0.8856 vs 0.8445 with revealed
  labels injected). This was the end of Stage-1 LB work.
- **Folder.** `experiments/E36_diverse_backbone_ensembles/`

#### E37 - Probe on the target StarCoder2-3b itself (Rule 5.d baseline)

- **Why.** After Rule 5.d we had never measured what a compliant (target-only) attack scores.
- **Methodology.** Same recipe as qw3 (seed 0, 1024-unit MLP, same schedule) on SC2-3b activations (frozen).
  Blends with the old mix at increasing target-probe weights (t1_tg05..tg80) and a second sweep t2_cmp00..cmp25
  (cmp00 = the probe alone; what the cmp share adds is not recorded).
- **Code / scripts.** `models/sonic_mia_src/tgt_probe.py`.
- **Weights / artifacts.** `probe_tgt3b.pt` and `tgt3b_*.npy` on Sonic scratch; root `sub_tgt3b.csv`, `sub_t1_tg*.csv`,
  `sub_t2_cmp*.csv`.
- **Results.** LB target probe alone **0.51690** (honest). t1_tg05 0.77105 ... tg80 0.73680 (inflated: old mix).
  t2_cmp10 0.55575, cmp18 0.58423, cmp25 0.60507.
- **What we learned.** A frozen target probe is far below the foreign-model mix; the Stage-2 work had to make the
  target itself stronger (runtime LoRA, E40).
- **Folder.** `experiments/E37_target_probe_diagnostic/`

### Phase 10 - Stage 2, target-only runtime notebook (2026-10-05 to 10-11)

From here on the goal is the Stage-2 re-run: unknown target, new files, no labels, our notebook trains whatever it
needs at run time. Rule 5.d (2026-10-01) requires the signal to come from the target.

#### E38 - Leave-one-model-out rehearsal of runtime probes

- **Why.** Measure which probe recipe survives an unseen target, using stand-in "hidden" models we never tuned on.
- **Methodology.** Featurise train.csv + validation.csv with each stand-in target (StarCoder2-3b, StarCoder2-7b,
  Mellum-4b-base, SmolLM2-1.7B, SmolLM3-3B-Base) in one batched pass over the first 1,024 tokens (`--max-len 1024`):
  hidden-state pools at 4 relative depths - `head` (mean over the first 512 tokens), `mean` (all 1,024), `mink`
  (mean over the 20% lowest-probability tokens) - plus 9 scalars (nll, nll_head, mink20, minkpp20, zlib, entropy,
  top-1 accuracy, nll std, ntok). MLP probe (hidden 1024, AdamW 1e-3, wd 1e-4, up to 60 epochs, patience 8).
  Recipes V0-V9: pools, scalars, linear vs MLP, bagging over 3 seeds, hard negatives (negatives in the top 5% get
  weight 1 + 3), novelty-weighted training, transductive standardisation, and blending with the Stage-1-style
  2,500-row `nov` probe. Leak control: anything that trains on revealed rows is cross-fitted over 2 stratified folds
  of the revealed rows. Metric: S with novelty against loss / Min-K / Min-K++ / zlib of the same stand-in model.
- **Code / scripts.** `src/s2_extract.py`, `src/s2_rehearsal.py`; Sonic `models/sonic_mia_s2r/run_rehearsal.sh`,
  `run_smoke.sh`.
- **Weights / artifacts.** Features `models/s2r/<model>_{train,validation}_{head,mean,mink,scalars}.npy` (not copied);
  results `models/sonic_mia_s2r/res_*.json`, log `reh_952101.log`.
- **Results (honest S, revealed rows, cross-fitted).** Raw attacks S 0.266-0.315. Per stand-in, V0 (head) / V2
  (head+mink) / V5 (bag3 head+mink+scalars) / V6 (hard negatives) / V7 (transductive):
  SC2-3b 0.501 / 0.526 / 0.531 / 0.544 / 0.557; SC2-7b 0.522 / 0.529 / 0.559 / 0.546 / 0.536;
  Mellum 0.510 / 0.544 / 0.571 / 0.572 / 0.563; SmolLM2 0.457 / 0.468 / 0.507 / 0.491 / 0.489;
  SmolLM3 0.475 / 0.454 / 0.486 / 0.482 / 0.486. `nov` alone 0.317-0.336; adding it at b 0.65 lowers S by 0.02-0.05
  everywhere (e.g. SC2-3b V5 0.531 -> 0.507).
- **What we learned.** (1) The Stage-1 `nov` probe's value was a leaderboard artifact; dropped. (2) Best recipe:
  bagged MLP on head + mink pools (+ hard-negative variant); honest S about 0.53 (SC2-3b), 0.57 (Mellum), 0.51
  (SmolLM2), 0.49 (SmolLM3). (3) TPR@1% on 2,500 rows rests on ~13 negatives (+-0.03 S): a lower-noise CV was
  needed (E39).
- **Folder.** `experiments/E38_loo_rehearsal_probe/`

#### E39 - 5-fold OOF CV over 51.5k rows; rich target features and FSD

- **Why.** Compare recipes with less noise, and test whether extra target-only feature families help.
- **Methodology.** 5-fold out-of-fold over all 51.5k labelled files (train + revealed), stratified by language x
  label, so the 1%-FPR threshold rests on ~250 negatives per fold. Configs C (head+mink+scalars, the E38 recipe),
  E (+hard negatives 3), R1-R5 (+rich = max/std/last pools; +small = FFN activity, log-prob and Min-K++ decile
  histograms, gradient norms; grad alone). FSD (Fine-tuned Score Deviation, ICLR'25): LoRA-tune SC2-3b as a causal
  LM on 2,000 train.csv non-members for 2 epochs (log: epoch losses 1.21 / 1.16, 45 min), then features = nll,
  mink20, minkpp20 with adapter off and on, and their deltas `delta_f(x) = f_ft(x) - f_base(x)`; the 2,000 FSD rows are
  excluded from evaluation.
- **Code / scripts.** `src/s2_cv.py`, `src/s2_cv_rich.py`, `src/s2_feat_rich.py` (one forward + backward pass per
  batch), `src/s2_fsd.py`; Sonic `run_rich.sh`, `run_fsd.sh`, `run_fsdcv.sh`.
- **Weights / artifacts.** `models/s2r/rich_sc3b_{train,validation}_{ffn,grad,hist,rich}.npy`,
  `models/s2r/fsd_sc3b_*.npy`; results `cv_sc3b*.json`.
- **Results (OOF S, SC2-3b).** C 0.532 (AUC 0.8547, TPR 0.217); R2 (+small) 0.533; R1 (+rich) 0.526; gradient profile
  alone 0.300 (AUC 0.575); small alone 0.368; avg(C, R3) 0.543. FSD run's folds: C 0.519; + FSD 0.523; FSD alone
  0.348 (AUC 0.657); avg(C, FSD) 0.473.
- **What we learned.** Gradient / FFN / histogram families add at most ~+0.01 S - not worth a backward pass in the
  T4 budget. FSD alone beats the loss attacks (0.657 vs ~0.56 AUC) but adds +0.004 on top of the probe. These
  families were reused later for the calibrated attack (E53-E54).
- **Folder.** `experiments/E39_oof_cv_rich_fsd/`

#### E40 - Runtime LoRA classifier on the target (LayerNorm head)

- **Why.** Stage 1's only step-change lever was adapting the backbone; in Stage 2 we must adapt the unknown target
  inside the notebook.
- **Methodology.** Built-in LoRA (no peft; peft failed to import on Kaggle): targets = every distinct `nn.Linear`
  leaf inside the decoder layer stack (found as the ModuleList of length `num_hidden_layers`); head = masked mean
  of the last kept hidden state -> LayerNorm -> Linear. Decoder truncated to half depth (step time on L40S ~3 s ->
  0.97 s). Rehearsal: checkpoint selection on revealed fold 0, metrics on fold 1 only; 3,065 steps; blend with the
  E38 probe on fold 1 at LoRA weights 0.3 / 0.5 / 0.7.
- **Code / scripts.** `src/s2_lora.py`, `src/s2_lora_debug.py`, `src/s2_lora_rehearsal.py`, `src/s2_blend.py`;
  Sonic `run_lora.sh`, `run_blend.sh`.
- **Weights / artifacts.** Scores `models/s2r/lora_{starcoder2-3b,Mellum-4b-base,SmolLM2-1.7B}.{npy,json}`.
- **Results (honest, fold 1).** Without the LayerNorm the head did not learn (outlier hidden dimensions); an early
  Mellum run stayed at selection AUC 0.54-0.59 over 3,065 steps (`lora_mellum.log`). After the fix: Mellum LoRA AUC
  0.894, TPR 0.333, S 0.616; probe 0.568; **0.7 LoRA + 0.3 probe 0.659**. SC2-3b: LoRA 0.505, probe 0.572, best blend
  (0.3 LoRA) 0.599. SmolLM2: LoRA 0.500, probe 0.487, best blend (0.7) 0.518.
- **What we learned.** Runtime LoRA on the target works and adds to the probe; the blend weight must be chosen
  per run (adaptive), because the LoRA is sometimes weaker than the probe.
- **Folder.** `experiments/E40_runtime_lora_target/`

#### E41 - Kaggle T4 Stage-2 entry v1 / v3 (runtime probe + LoRA)

- **Why.** Produce a real artifact that runs on Kaggle's 2x T4 inside the time limit.
- **Methodology.** `src/s2_entry.py` (+ s2_extract, s2_lora inlined by `kaggle/build_entry_nb.py`). A zero-shot score
  is written within ~15 min and overwritten by each stronger stage; throughput is measured first and the number of
  featurised training files and the LoRA budget are planned to fit; fp16 on T4 (bf16 is emulated there); OOM
  fallback to neutral features. Probe = bagged MLP on head + mink pools; LoRA = half depth, 2 epochs; blend weight
  chosen on ~1,500 held-out labelled rows. Before 2026-10-07 the notebook trained its probes on train.csv **plus the
  revealed validation rows** (`s2_entry.py`: "train + labeled validation"); `PC_HOLDOUT_EVAL=1` (default since then)
  removes them.
- **Code / scripts.** `src/s2_entry.py`, `kaggle/build_entry_nb.py`, `kaggle/s2entry/alienx-stage2-entry.ipynb`
  (private kernel `aifahim/alienx-stage2-entry`).
- **Weights / artifacts.** None (runtime). Root `sub_s2entry_v1.csv`, `sub_s2entry_v3.csv`.
- **Results.** Kaggle T4x2: v1 probe only, 151 min, LB **0.58390** (inflated: pre-holdout); v3 probe + 2 LoRA runs
  (1.1 epoch each), adaptive w 0.3, 498 min, LB 0.60323 (inflated); k01 one data-parallel LoRA (r64, 2.1 epochs,
  hard negatives, w 0.5), 492 min, LB 0.62270 (inflated); v06 on Kaggle 0.59937 (inflated). Later run 2026-11-11:
  "v07b probe-only (no LoRA) + layer-wise JSD features; held-out probe AUC 0.8401", LB 0.58951 (submitted after the
  holdout default, so probably honest; details not recorded).
- **What we learned.** Measured T4 limits: extraction 178-250 ms/file at 512 tokens; full-depth LoRA ~20 h/epoch on
  a T4; Kaggle allows 2 concurrent GPU sessions and 30 GPU-hours a week (exhausted 2026-10-07). Sonic V100s were used
  as T4 proxies from then on.
- **Folder.** `experiments/E41_kaggle_entry_v1_v3/` (includes `poison-chalice-samia/README.md` and `RESULTS.md`).

#### E42 - Variant notebooks v01-v25 (pre-holdout, leaky)

- **Why.** Find the best LoRA recipe for the entry (epochs, rank, context, hard negatives, whole-file windows,
  seeds, self-training).
- **Methodology.** Same notebook code, only the first config cell differs; run on Sonic exactly as Kaggle would
  (fresh namespace) with `run_var.sh` -> `devtest/run_nb.py`, SC2-3b target, L40S / A100 / V100. Variants: v03 3
  epochs, v04 LoRA 1,024 tokens, v06 hard negatives x2, v07 random windows + 4-window scoring, v08 rank 128 lr 5e-5,
  v09 2 seeds, v15 + probe on adapted states, v16-v25 rank 128 with 3-8 epochs, 256-1,024 tokens, hard negatives,
  self-training (v23), rank 256 lr 7e-5 (v18).
- **Code / scripts.** `models/sonic_mia_s2r/var/run_var.sh`, `devtest/run_nb.py`; notebooks
  `poison-chalice-samia/v*/` (built by `kaggle/build_entry_nb.py --variants`).
- **Weights / artifacts.** LoRA + probe states for runs after 2026-10-07 in `models/s2r/ckpt/<variant>/`; earlier
  variants saved no weights. Variant CSVs and logs copied.
- **Results (LB inflated - trained on revealed rows).** v06 0.63399, v07 0.61789, v03 0.67027, v04 0.64266,
  v08 0.68064, v09 0.63544, v15 0.67201, v16 0.70770, v17 0.71412, v19 (rank 128, lr 5e-5, 5 ep, hard negatives)
  **0.74479**, v20 0.71885, v21 0.72151, v22 0.69660, v23 0.69505, v24 0.71846, v25 0.70969; v18 diverged (sel AUC
  0.6501, not submitted). Research blends of variant CSVs: v03+v06 0.65458, 2*v03+v06 0.65816, v03+v06+v07 0.63897.
- **What we learned.** Under the leak, "more epochs" looked like the main lever (2 ep 0.681 -> 3 ep ~0.71 -> 5 ep
  0.72-0.745). E45 showed this was memorisation of the revealed rows.
- **Folder.** `experiments/E42_variant_notebooks_v01_v25/`

#### E43 - T4-budget emulation e1-e8 and data-parallel k01-k04 (leaky)

- **Why.** Choose a recipe that fits Kaggle's T4 budget.
- **Methodology.** `PC_BUDGET_HOURS=2.4` on one L40S (~1.6 h LoRA ~ 6.5 h of T4x2 data-parallel LoRA); k-runs on
  2x V100 with data-parallel LoRA (`train_lora_dp`). Knobs: LoRA max_len 192/256/384/512, hard negatives, lr, depth
  0.33, global batch.
- **Code / scripts.** As E42 (`s2_entry.py`, `s2_lora.py` `train_lora_dp`).
- **Weights / artifacts.** `models/s2r/ckpt/` (later runs only); CSVs and logs copied.
- **Results (LB inflated).** e1 (len 512) 0.65708; e4 (len 384) 0.70615; **e5 (len 256, hard negatives) 0.73406**;
  e8 (e5 replicate, no hard negatives) 0.72429; e6 (len 384, no hard negatives) 0.70136; e7 (len 192) 0.69935;
  e2 (lr 1e-4) diverged; e3 (depth 0.33) sel 0.8085, not submitted. k02 (2x V100, global batch 32) 0.65695; k03 (split
  batch 16, len 384) 0.67260; k04 (len 256, hard negatives, 2.6 h) 0.71275.
- **What we learned.** At T4 budget, 256-token LoRA windows were best (more epochs fit in the budget); doubling the
  batch halves updates per epoch. Differences < ~0.02 were LB noise.
- **Folder.** `experiments/E43_t4_budget_emulation/`

#### E44 - Leak diagnostic: revealed labels on the public LB (decisive)

- **Why.** The rival "fire" scored 0.77-0.82 with a public script that injects the revealed labels; we needed to
  know whether the LB scores the revealed rows.
- **Methodology.** Submission with the revealed labels copied on the public half and constant 0.5 on the hidden
  half, no model (user-approved). Then, LB-only (user-requested): revealed labels + model predictions on the hidden
  half, for v19 and for the Stage-1 blend `sub_z2_cl05_c40`.
- **Code / scripts.** Ad hoc (files in `poison-chalice-samia/research/`).
- **Weights / artifacts.** `sub_diag_revealed_only.csv`, `sub_inject_v19.csv`, `sub_inject_z2cl05c40.csv`.
- **Results.** Labels only: **0.68209** (expected ~0.25 if only hidden rows were scored; analytic value for
  "revealed perfect, hidden blank" 1/2(0.875 + 0.49) = 0.68). Injected v19: 0.84451; injected old blend: 0.88560
  (both inflated by construction; not method results).
- **What we learned.** The public LB scores all 5,000 rows, so every model trained on the revealed rows is partly
  graded on its own training data. Because the revealed half is identical in both injected files, their difference
  measures hidden-half skill only: the foreign-backbone blend carried more unseen-file signal than the target-only
  notebook. From here every Stage-2 number is honest held-out.
- **Folder.** `experiments/E44_leak_diagnostic_injection/`

#### E45 - Honest re-runs with PC_HOLDOUT_EVAL=1 (h1-h4)

- **Why.** Re-measure the best recipes with no evaluation row in training.
- **Methodology.** Same notebook, `PC_HOLDOUT_EVAL=1`. h1 = T4 budget, rank 128, LoRA 256 tokens, hard negatives;
  h2 = same with 512 tokens; h3 = full budget, rank 128, 5 epochs, hard negatives; h4 = full budget, rank 128,
  3 epochs.
- **Code / scripts.** As E42; logs `var/h*.log`.
- **Weights / artifacts.** `models/s2r/ckpt/h2_t4_len512/`, `h3_full_r128_5ep/`, `h4_full_r128_3ep/`
  (`lora_run0.pt`, `probe_hn*_s*.pt`).
- **Results (LB honest).** h1 **0.59170** (leaky equivalent e5 0.734 / e8 0.724); h2 0.56549 (e1 0.657); h3 0.53414
  (v19 0.745; LoRA selection AUC 0.837 < probe); h4 0.58601 (v17 0.714).
- **What we learned.** The leak was worth ~0.14. Honest target-only level on SC2-3b ~0.57-0.59, matching the E38
  rehearsal. "More epochs" was a leak artifact (memorising revealed rows); 256-token windows survive honestly
  (+0.026).
- **Folder.** `experiments/E45_honest_reruns_h1_h4/`

#### E46 - Target + pre-trained CodeLlama-34B reference adapter (A/B/C matrix)

- **Why.** E44 showed foreign backbones carry more unseen-file signal. Organisers allowed reference models trained on
  train.csv labels combined with the target's scores, and pre-trained adapters. Train the reference once, offline,
  and ship it.
- **Methodology.** Reference LoRA classifiers trained offline on train.csv minus the md5 selection rows (no
  validation rows): CodeLlama-34B (and Qwen2.5-Coder-32B), rank 64, 512 tokens, 3 epochs, half depth, budget 20 h
  (`s2_ref_pretrain.py`). In the notebook (`PC_REF_ADAPTERS`), the reference adapter scores the files and is
  blended with the target side (probe + runtime LoRA); the reference share is chosen from selection AUC. Matrix over
  hidden-model stand-ins: A = target only, B = + CodeLlama-34B, C = + CodeLlama-34B + Qwen-32B. All honest
  (holdout on). Compatibility checked on transformers 4.48.3 (oldest allowed by the starter kit) and 5.16.
- **Code / scripts.** `src/s2_ref_pretrain.py`, `scripts/sonic/run_refpre.sh`, `src/s2_entry.py` (`PC_REF_*`).
- **Weights / artifacts.** `models/s2r/refadapters/cl34_r64_l512_e3.pt`, `qw32_r64_l512_e3.pt` (later the cl34 / qw32
  helpers of E47); run states `models/s2r/ckpt/m_*/`.
- **Results (LB honest).** SC2-3b: A 0.586 (h4), B **0.66463** (ref selection AUC 0.932 vs target side 0.910 -> ref
  weight 0.6), C **0.67049**. SmolLM2: A 0.55090, B 0.65470 (ref weight 0.75), C **0.67463**. Mellum: A 0.58902,
  B 0.63245. SC2-7b: A 0.58513, B 0.59476 (reference stage OOM -> target only).
- **What we learned.** References lift every target to ~0.63-0.675 and shrink the spread between targets. This led to
  the multi-helper design (E47-E52) - and to the compliance question settled by the 2026-10-14 dependency test.
- **Folder.** `experiments/E46_target_plus_codellama_ref/`

### Phase 11 - Stage 2, helper solution (2026-10-20 to 11-09)

#### E47 - Helper LoRA classifiers on public code models, and target LoRAs

- **Why.** Several strong, different helpers fused with the target should beat one reference.
- **Methodology.** One recipe for every model (`train_lora`): first 50% of decoder layers, LoRA on all attention +
  MLP projections, mean-pooled last kept state -> LayerNorm -> Linear; rank 64 (helpers) / 128 (target), alpha 2r,
  dropout 0.05; lr 5e-5 (LoRA) and 5e-4 (head + LayerNorm); AdamW wd 0; 50-step warm-up then linear decay to 5%;
  clip 1.0; bf16 + gradient checkpointing; batch 4 x accum 4 = 16; 3 epochs = 8,913 steps over 47,522 rows (selection
  rows md5 % 33 == 0); eval every 500 / 1,000 steps on the selection rows; best checkpoint kept; first 512 tokens;
  seed 0; no hard negatives. Scored on all 5,000 validation rows (never trained on). Target LoRAs (stage-2 recipe,
  rank 128) for SC2-7b, SmolLM2-1.7B, SC2-3b, Mellum-4b were re-scored from saved adapters.
- **Code / scripts.** `src/s2x_ref.py` (qw14, ds33, ds67, q35_27, sc15), `src/s2_ref_pretrain.py` (cl34, qw32),
  `src/s2_lora.py`; Sonic `scripts/sonic/run_x.sh`.
- **Weights / artifacts.** Adapters `models/s2r/x/{qw14,ds33,ds67,q35_27,sc15}_icse.pt`,
  `models/s2r/refadapters/{cl34,qw32}_r64_l512_e3.pt`; validation scores `models/s2r/x/*_val.npy` (copied, 40 KB each);
  run table `sonic_runs_table.csv` (generated from every Sonic LoRA/probe log).
- **Results (honest, revealed rows; S raw / S with per-language rank).**

  | adapter | base model | sel AUC | best step | train min | AUC | TPR@1% | S raw | S ranked |
  |---|---|---|---|---|---|---|---|---|
  | cl34 | CodeLlama-34B | 0.9217 | 6000 | 973 | 0.9361 | 0.342 | 0.6509 | 0.6502 |
  | qw32 | Qwen2.5-Coder-32B | 0.9248 | 5942 | 958 | 0.9278 | 0.266 | 0.5898 | 0.6509 |
  | qw14 | Qwen2.5-Coder-14B | 0.9219 | 5942 | 438 | 0.9355 | 0.371 | 0.6666 | 0.6601 |
  | q35_27 | Qwen3.5-27B (stopped at 6,700 steps) | 0.9148 | 3000 | 1083 | 0.9135 | 0.427 | 0.6682 | 0.6733 |
  | ds33 | DeepSeek-Coder-33B | 0.9240 | 6000 | 987 | 0.9276 | 0.274 | 0.6024 | 0.6096 |
  | sc15 | StarCoder2-15B | 0.9099 | 7000 | 474 | 0.9067 | 0.290 | 0.5968 | 0.5975 |
  | ds67 | DeepSeek-Coder-6.7B | 0.9139 | 8000 | 217 | 0.9122 | 0.313 | 0.6154 | 0.6117 |
  | t_sc7b | StarCoder2-7b (target, r128) | 0.9020 | 8286 | 256 | 0.8957 | 0.342 | 0.6183 | 0.6239 |
  | t_smol17 | SmolLM2-1.7B (target) | - | - | - | 0.8695 | 0.239 | 0.5786 | 0.5568 |
  | t_mel4b | Mellum-4b (target) | - | - | - | 0.8343 | 0.198 | 0.5352 | 0.5159 |
  | t_sc3b | StarCoder2-3b (target) | - | - | - | 0.8361 | 0.188 | 0.5182 | 0.5141 |

  Scoring 4 chunks per file instead of the first 512 tokens: cl34 0.6371 (-0.014), ds67 0.5737 (-0.04). A ds67 run
  with the FSE archive added (`x_x_ds_fse`) did not finish.
- **What we learned.** Every helper alone is 0.60-0.67; the target LoRAs are weaker (0.51-0.62). Training on GPUs:
  L40S for most helpers; times 3.6-18 h each.
- **Folder.** `experiments/E47_helper_lora_classifiers/`

#### E48 - Tuning sweep on the DeepSeek-Coder-6.7B helper

- **Why.** Before adding more models, check how much one model can be tuned.
- **Methodology.** ds67 baseline (E47 recipe) vs one change each: seeds 1/2, rank 16/128, lr 1e-4, 256 tokens, 75%
  of layers, hard negatives x3, random 512-token training window, middle-layer pooling, comments stripped,
  whitespace normalised. Averages of 3 seeds and of 7 variants.
- **Code / scripts.** `src/s2x_ref.py` (flags), `scripts/sonic/run_x.sh`.
- **Weights / artifacts.** `models/s2r/x/ds67_*.pt` and `ds67_*_val.npy` (scores copied).
- **Results (honest S raw / ranked).** baseline 0.6154 / 0.6117; seed1 0.6353 / 0.6182; seed2 0.6089 / 0.6098;
  r16 0.6277 / 0.6101; r128 0.6221 / 0.6260; lr 1e-4 0.5951 / 0.6014; len 256 0.6104 / 0.6135; d75 0.6340 / 0.6458;
  hard neg x3 0.6187 / 0.6079; random window 0.5849 / 0.5776; middle-layer pooling 0.5794 / 0.5694; no comments
  0.6133 / 0.5744; whitespace-normalised 0.6217 / 0.5953. 3-seed average 0.638; 7-variant average 0.652 alone but
  it lowers the full mix.
- **What we learned.** Seed noise ~+-0.013 S; most knobs are within it. Clearly worse: chunked scoring, random
  windows, middle-layer pooling, stripping comments (comments carry signal). Mildly better: 75% of layers (+0.03
  ranked) at 1.5x cost. Gains come from adding different strong models, not from tuning one.
- **Folder.** `experiments/E48_ds67_tuning_sweep/`

#### E49 - Honest blends, transductive post-processing and stacking (S 0.7467)

- **Why.** Find the best honest combination of helpers and the target.
- **Methodology.** `s2x_blend.py`: AUC / TPR / novelty / S for components and blends, blend weights chosen on one
  half of the revealed rows and tested on the other (2-fold, both directions). `s2x_post.py`: transductive
  calibration using only unlabelled evaluation files - per-language rank normalisation, per-length-bin, both.
  `s2x_stack.py`: logistic regression and HistGradientBoosting combiners over component scores + target zero-shot
  statistics, repeated stratified 5-fold OOF on the revealed rows (optionally novelty-weighted). Final fusion:
  per-language rank average (section 3).
- **Code / scripts.** `src/s2x_blend.py`, `src/s2x_post.py`, `src/s2x_stack.py`; exact scores `src/s3_components.py`,
  inventory `src/s3_inventory.py`.
- **Weights / artifacts.** Inputs are the `*_val.npy` files of E47 (copied there).
- **Results (honest).** **cl34 + qw32 + qw14 + ds33 + ds67 + target sc7b: S 0.7467, AUC 0.9531, TPR@1% 0.544.**
  Helpers only (target removed): 0.7408 (AUC 0.9539, TPR 0.527). + q35_27 or + sc15: lower (equal-weight mix
  saturates ~0.74). Target-weighted alternatives: product of target and helper mean ~0.718; 50/50 target vs helper
  mean ~0.721 (0.67-0.69 with SmolLM2 / SC2-3b / Mellum as target). Per-language ranking matters for some
  components (qw32 0.5898 raw -> 0.6509 ranked). Stacking and length-bin results: not recorded beyond the choice of
  per-language ranks.
- **What we learned.** Averaging six different judges gives +0.08 over the best single one. But the helpers carry
  almost all of it (0.741 of 0.747) - the compliance risk raised with the organiser on 2026-10-25.
- **Folder.** `experiments/E49_honest_blends_post_stack/`

#### E50 - Model-free bias (shortcut) check of the data

- **Why.** Members = exact duplicates in Stack v1 and v2; the construction could leak non-memorisation cues (age,
  licence headers, length, near-copies).
- **Methodology.** No LLM; fitted on train.csv, scored on revealed rows: (1) surface features (length, lines, years
  mentioned, licence / copyright, whitespace style) -> GBM; (2) character n-grams -> logistic regression; (3) nearest
  train neighbour by word TF-IDF cosine -> its label. Then score a submission on "unbiased" slices: rows without a
  year, rows far from any train file (sim < 0.5 / < 0.3), the shortcut-ambiguous middle 50%, and AUC within deciles
  of the combined shortcut score.
- **Code / scripts.** `src/s2x_bias.py`, `src/s3_bias.py`, `scripts/sonic/run_s3bias.sh`.
- **Weights / artifacts.** `models/s2r/x/bias_scores.npy` (copied).
- **Results.** Files mentioning 2022-24 are ~23% members (non-members skew newer). Surface GBM AUC 0.612 (0.6122);
  char n-gram LR AUC 0.683 (TPR@1% ~7%); nearest-neighbour label AUC 0.52 (no train/validation leak); no exact
  duplicates in train. Main mix: AUC ~0.95 on bias-free slices and 0.9445 within shortcut deciles. Calibrated entry
  (E56): AUC 0.702 overall, 0.675 within deciles.
- **What we learned.** Validation is close to unbiased; the model signal is not just the shortcuts. Honest Stage-2
  expectation for the mix ~0.70-0.75.
- **Folder.** `experiments/E50_data_bias_check/`

#### E51 - Trimming helpers to the layers their adapters use (121 GB package)

- **Why.** The adapters use only the first half of each model; the package must fit 200 GB disk and load fast.
- **Methodology.** Load each full model in bf16, keep the first k = round(layers x 0.5) decoder layers (+ embeddings,
  final norm, lm_head), set `num_hidden_layers = k`, save as safetensors (5 GB shards) + tokenizer to
  `<pkg>/models/<name>/`; save the adapter with `depth=1.0` and provenance to `<pkg>/adapters/<name>.pt`.
- **Code / scripts.** `src/s2x_trim.py`, `scripts/sonic/run_trim.sh`.
- **Weights / artifacts.** `models/s2pkg/` (60 files, 121 GB, verified byte for byte against Sonic) - not copied.
- **Results.** cl34 24/48 layers 31.9 GiB; qw32 32/64 32.0 GiB; qw14 24/48 15.2 GiB; ds33 31/62 31.5 GiB; ds67 16/32
  6.5 GiB; total 121 GB. Rank correlation with untrimmed models 1.0000, identical AUC.
- **What we learned.** Trimming is lossless and halves memory; the package is sent as a download link (organisers
  accept links above the 5 GB form limit).
- **Folder.** `experiments/E51_helper_trimming_package/`

#### E52 - Full Stage-2 rehearsal of the helper solution (S 0.7314)

- **Why.** Run the whole pipeline the way the organisers will: one GPU, offline, fresh process, target trained in
  the run.
- **Methodology.** `s2x_stage2.py`: (1) train the target LoRA on `MODEL_PATH` (SC2-7b stand-in; depth 0.5, rank 128,
  lr 5e-5, 3 epochs, 512 tokens, time cap 10 h); (2) score the manifest; (3) score with each shipped helper, one at a
  time on the GPU (`skip_train=True`); (4) per-language rank average; log time, peak GPU and RAM per stage.
  `HF_HUB_OFFLINE=1`, empty HF home. Notebook form built by `kaggle/build_s2x_nb.py` -> `stage2_submission.ipynb`.
- **Code / scripts.** `src/s2x_stage2.py`, `kaggle/build_s2x_nb.py`, `stage2_submission.ipynb`,
  `scripts/sonic/run_stage2.sh`, `run_stage2_h.sh`.
- **Weights / artifacts.** `models/s2r/stage2_run/` (target and helper score arrays, submission.csv - copied;
  manifest.csv 37 MB not copied); package `models/s2pkg/`.
- **Results.** Target SC2-7b trained from scratch on an A100-40GB: 4.4 h, 8,913 steps, selection AUC 0.897, peak GPU
  11.2 GiB, RAM 7.2 GiB. Helpers on an H100 (the A100-40GB ran out of memory on cl34): 15.5 min total, peak GPU
  37.2 (cl34) - 65.2 GiB (ds33), RAM 12 GiB. **Final S 0.7314, AUC 0.9524.** Fresh target vs original target S 0.610
  vs 0.618 (training noise). Notebook form checked with saved target scores + one helper: rank correlation 0.99995.
  First attempts failed on `/usr/bin/time` missing and on the 40 GB OOM.
- **What we learned.** Fits the organisers' job (~4.5-5 h, <= 65 GB GPU, 12 GB RAM). A GPU memory leak between helpers
  (an old closure kept the previous model alive) was fixed after the rehearsal (expected peak ~47 GB; not re-run).
  This is the "alternative" solution kept in `final_notebook_alt_docs/`; the open issue was compliance (E55, E66).
- **Folder.** `experiments/E52_full_stage2_rehearsal/`

### Phase 12 - Stage 2, calibrated attack on the target (2026-10-30 to 11-09)

Trigger: the 2026-10-28 ruling that probes "should target the model and not the data". A content classifier
trained on train.csv (all helper LoRAs; helpers alone 0.741) may not transfer to a held-out model trained on other
data. Design rule for this phase: no classifier ever sees file content or hidden states; only per-file attack
signals of a frozen target (optionally minus a frozen reference) enter a low-capacity calibrator fitted on
train.csv labels. All scores honest, revealed rows. Numbers in this phase were supplied by the user from the
2026-10-30 to 11-09 work and checked against the Sonic logs where a log exists.

#### E53 - Raw target attacks and a logistic calibrator over target scalars

- **Why.** Establish what a model-targeted, label-calibrated attack can reach, on five candidate targets.
- **Methodology.** Frozen-model scalars from `s2_extract.py` (1,024 tokens): nll, head nll, Min-K 20%, Min-K++ 20%,
  zlib ratio, entropy, top-1 accuracy, nll std (ntok excluded: length is not model behaviour). Targets SC2-3b,
  SC2-7b, Mellum-4b, SmolLM2-1.7B, SmolLM3-3B. (raw) each scalar alone; (cal) StandardScaler + logistic regression
  over the 8 scalars, fitted on train.csv; (ref) calibrator over target-minus-reference differences, for every
  reference; (transfer) calibrator fitted on model A applied unchanged to model B; (noLM) the same calibrator over
  model-free length features only.
- **Code / scripts.** `src/s3_calib.py`.
- **Weights / artifacts.** Features `models/s2r/<model>_*_scalars.npy`; log `models/sonic_mia_s2r/s3_calib_1050452.log`.
- **Results.** Raw attacks: S 0.20-0.31 (AUC 0.39-0.61); e.g. SC2-3b loss 0.2825, Min-K 0.2854, zlib 0.2979; the
  Min-K%++ scalar from this extractor ranked inversely (AUC 0.39-0.46). Calibrator: SC2-3b 0.3230, SC2-7b 0.3255,
  Mellum 0.3538, SmolLM2 0.3010, SmolLM3 0.3026 (S 0.30-0.35). Transfer A -> B: 0.30-0.35, i.e. the weights transfer
  unchanged. No-model floor: length + compressibility 0.2704, ntok only 0.2733 (S 0.270). Target + (- reference)
  differences: up to 0.3612 (SC2-3b with Mellum) / 0.3711 (Mellum with SmolLM2).
- **What we learned.** A calibrated attack over the target's own outputs is only ~0.05-0.08 above a length-only
  floor. Calibration weights are model-agnostic (good for an unseen target), but the level is low.
- **Folder.** `experiments/E53_raw_attacks_calibrator/`

#### E54 - Gradient / FFN / histogram families, FSD and small references

- **Why.** Add the richer target-only families of E39 and FSD under a stronger (GBM) calibrator.
- **Methodology.** SC2-3b. HistGradientBoosting (max_iter 300, lr 0.05, 15 leaves; combo: mean of seeds,
  max_iter 400, lr 0.04, 15 leaves) over: scalars; + log-prob / Min-K++ decile histograms (hist); + per-layer
  gradient norms (grad); + per-layer FFN activity (ffn); FSD deltas (target LoRA-tuned on 2,000 train non-members;
  those rows dropped from fitting); + target-minus-reference differences for 2 small references (Mellum-4b,
  SmolLM2-1.7B) or 4.
- **Code / scripts.** `src/s3_rich.py`, `src/s3_combo.py` (features from `src/s2_feat_rich.py`, `src/s2_fsd.py`).
- **Weights / artifacts.** `models/s2r/rich_sc3b_*.npy`, `models/s2r/fsd_sc3b_*.npy`; logs `s3_calib_1050452.log`
  (rich part), `s3_combo_1050458.log`.
- **Results (S, SC2-3b).** scalars GBM 0.347; + FFN 0.369; + hist + grad + FFN 0.368; FSD alone 0.341; scalars + FSD
  0.354; all + FSD, no references 0.379; all (no FSD) + 2 refs 0.419; **all + FSD + 2 refs (Mellum, SmolLM2) 0.428**;
  + 4 refs 0.429.
- **What we learned.** The references add the most (+0.05), which raised the question whether they detect membership
  on their own (E55).
- **Folder.** `experiments/E54_rich_fsd_refs_combo/`

#### E55 - Dependency test: references alone vs target + references

- **Why.** Organiser's test: the pipeline must not work with the target removed. A reference is acceptable only if
  it is near the no-model floor by itself.
- **Methodology.** Same GBM calibrator fed (a) only a reference model's own signals, no target; (b) target rich +
  FSD + (target - reference) differences; (c) differences only. Small references (Mellum + SmolLM2) and big frozen
  non-Stack code models extracted on a 20k train subset at 1,024 tokens (`run_refx.sh`): CodeLlama-34B,
  Qwen2.5-Coder-32B, Qwen2.5-Coder-14B, DeepSeek-Coder-33B, DeepSeek-Coder-6.7B.
- **Code / scripts.** `src/s3_dep.py`, `src/s3_ref2.py`, `scripts/sonic/run_refx.sh`, `scripts/sonic/run_s3.sh`.
- **Weights / artifacts.** Frozen reference features `models/s3ref/<ref>_{train_s20k,validation}_*.npy` (not
  copied); logs `s3_dep_1050462.log`, `s3_ref2_1050782.log`, `s3_ref2_1050783.log`, `refx_*.log`.
- **Results (S; alone / target + ref).** Mellum + SmolLM2 refs alone **0.384 -> fails** (4 refs alone 0.397);
  differences only 0.366. Big references: CodeLlama-34B 0.470 / 0.578 (fails); Qwen-32B 0.355 / 0.411; Qwen-14B
  0.345 / 0.403; DeepSeek-33B **0.307 / 0.383 (clean)**; DeepSeek-6.7B **0.308 / 0.368 (clean)**; DS33 + DS67 0.327 /
  0.384; all 5 refs 0.540 / 0.579. Target alone (rich + FSD, 20k) 0.374.
- **What we learned.** Small code models and CodeLlama "know" membership by themselves (shared GitHub data or
  distribution cues), so they fail the dependency test. The two DeepSeek models are near the floor (0.27) alone and
  add ~+0.01 as a difficulty baseline: chosen as the only references for E56.
- **Folder.** `experiments/E55_dependency_test_refs/`

#### E56 - Calibrated target-attack entry: H100 rehearsal and Kaggle T4 version

- **Why.** Package the most compliant design as a Stage-2 entry.
- **Methodology.** `s3_entry.py`, per file: (1) 8 target scalars (one forward pass); (2) loss-landscape signals
  (fwd + backward: log-prob and Min-K++ deciles, per-layer gradient norms, per-layer FFN activity); (3) FSD on the
  target (LoRA-tune on 2,000 known non-members disjoint from the calibration sample); (4) target-minus-reference
  differences of (1) for frozen DeepSeek-Coder-33B and 6.7B. GBM calibrator (seed-averaged, max_iter 400, lr 0.04,
  15 leaves) fitted on a 20k train.csv sample (labels only); 1,024 tokens; 147 features. Kaggle T4 version: 512
  tokens, 8k calibration rows, DeepSeek-6.7B only (reference features on the calibration sample shipped in
  `kaggle/s3reffeats/`, private).
- **Code / scripts.** `src/s3_entry.py`, `kaggle/build_s3_nb.py`, `kaggle/s3entry/alienx-stage2-final.ipynb`
  (private kernel `aifahim/alienx-stage2-final`), `scripts/sonic/run_s3entry.sh`; bias scoring `src/s3_bias.py`.
- **Weights / artifacts.** Package `/scratch/25275311/s3pkg` (refs + ref_feats; Sonic only); `kaggle/s3reffeats/
  ds67_cal_scalars.npy` (2 MB, left in place, not copied); output
  `/scratch/25275311/s3run/{sc3b,kaggle_v1}/submission.csv` (Sonic only).
- **Results.** Sonic H100 rehearsal, SC2-3b target: **honest S 0.389, AUC 0.702, TPR@1% 0.082**; bias-removed AUC
  within shortcut deciles 0.675; 58 min (refs 13.8 + 3.1 min, target signals 6.8, landscape 16, FSD 18); peak GPU
  70.4 GB (DeepSeek-33B), RAM 64 GB. Mellum run cancelled after the references; SC2-7b run OOM on a 40 GB A100.
  Kaggle T4 version: public **LB 0.34526 (honest)**, honest S 0.347 (AUC 0.664), 5.1 h. The user rejected this
  pipeline as too low.
- **What we learned.** The compliant-by-construction design costs ~0.35 S against the helper mix. The next phase
  went back to supervised use of the target itself, which the organiser then approved (answers 3-4).
- **Folder.** `experiments/E56_calibrated_entry_rehearsal_kaggle/`

### Phase 13 - Stage 2, target-only campaign (2026-11-09 to 11-19)

Goal set by the user on 2026-11-09: a Stage-2 solution that uses only the target model, honest, on the organisers'
job, aiming at >= 0.75 S on any target. Runner `src/s2x_ref.py` (LoRA, with `--depth`, `--max-len`, `--epochs`,
`--rank`, `--lr`, `--pseudo`, `--val-fold`, `--extra`, `--abort-below`), `src/s4_probe.py` (probe),
`src/s4_blend.py` (rank blends). Default: rank 128, lr 5e-5, 3 epochs, 512 tokens, depth 0.5. Every run's GPU,
step-1,000 selection AUC, s/step, best step, scores and minutes are in `sonic_runs_table.csv` (E57 folder).

#### E57 - LoRA classifier sweep on the target models

- **Why.** The baseline target LoRAs (E47: SC2-3b 0.514, Mellum 0.516, SmolLM2 0.557, SC2-7b 0.624) were far below
  the helpers; find what makes the target itself strong.
- **Methodology.** One change at a time on SC2-3b and SC2-7b, plus SmolLM2 and Mellum: depth 0.75 / 1.0 (all layers),
  1,024 tokens, 5 epochs, rank 256, lr 1e-4, the last 2,000 characters (`tail`), middle chunk, seeds. Training on
  train.csv minus the selection rows; scored on all 5,000 validation rows.
- **Code / scripts.** `src/s2x_ref.py`, `scripts/sonic/run_x.sh`; logs `x_t2_*.log`.
- **Weights / artifacts.** Adapters `models/s2r/x/t2_*.pt`; scores `t2_*_val.npy` (copied).
- **Results (honest; AUC / S ranked, from final_notebook_docs/SCORES.md).** SC2-3b: depth 0.5 0.836 / 0.514; d75
  0.894 / 0.603; **d100 0.894 / 0.601**; d100 5 epochs 0.897 / 0.600; d100 1,024 tokens 0.898 / 0.590 (first try got
  stuck, 0.403); rank 256 0.873 / 0.562; lr 1e-4 0.601 / 0.322 (stuck); tail 0.824 / 0.519. SC2-7b: baseline 0.896 /
  0.624; d75 0.899 / 0.628; d100 0.899 / 0.620; 1,024 tokens 0.901 / 0.621; 5 epochs 0.755 / 0.445 (stuck). SmolLM2:
  baseline 0.870 / 0.557; d100 0.885 / 0.587. Mellum: d75 / d100 / d100b / tail / kd60 AUC 0.54-0.77, S 0.29-0.45:
  all failed to train properly. Typical time: SC2-3b d100 255 min (L40S), SC2-7b d100 519 min (A100-40GB).
- **What we learned.** The one change that mattered: use all of the target's layers (SC2-3b 0.514 -> 0.601).
  Longer context, more epochs, more rank or a higher lr do not help. Runs on Sonic's L40S GPUs (SC2-7b, Mellum)
  failed to learn; later runs used A100/H100 (the organisers' GPU family).
- **Folder.** `experiments/E57_target_lora_sweep/`

#### E58 - Training on revealed rows (cross-fitted) and self-training

- **Why.** The user asked for two final variants, with and without the revealed validation rows; and self-training
  on the scored files could adapt to the evaluation distribution.
- **Methodology.** `--val-fold f`: train on train.csv + the revealed rows of the md5 half `1-f`
  (`int(md5(sample_id),16) % 2`), report metrics on half f only (1,250 rows). `--pseudo` (ps10): self-training with
  the most confident 10% + 10% of the unlabelled evaluation files as pseudo-labels.
- **Code / scripts.** `src/s2x_ref.py` (`--val-fold`, `--pseudo`); logs `x_t2_*_vf*.log`, `x_t2_*_ps10*.log`.
- **Weights / artifacts.** `models/s2r/x/t2_*_vf*.pt`, `t2_*_ps10*.pt`; scores copied.
- **Results (honest).** SC2-3b vf0 / vf1 AUC 0.910 / 0.889, S 0.580 / 0.604 (vs 0.601 without); SC2-7b vf0b / vf1b
  0.904 / 0.874, S 0.616 / 0.603 (vs 0.620). Self-training: SC2-3b 0.875 / 0.585, SC2-7b 0.885 / 0.610. Probes with
  revealed rows (`p_*_vf0/1`): within +-0.02 of the plain probe (E61).
- **What we learned.** 1,250 extra in-distribution rows add nothing measurable to 47.5k train rows; self-training
  hurts slightly. The "with revealed rows" variant has no honest advantage.
- **Folder.** `experiments/E58_revealed_rows_selftrain/`

#### E59 - Pair structure in validation and FSE-2026 overlap check

- **Why.** (1) If validation contained member / non-member twins, a pair-aware method could exploit it.
  (2) Before using FSE-2026 files as an unlabelled distillation pool, prove they do not overlap our data.
- **Methodology.** Word TF-IDF nearest neighbour inside validation and inside a 20k train sample; label agreement of
  near-twins on revealed rows; member rates per language. Exact-content overlap of the 652,499-row FSE archive with
  train.csv and validation.csv.
- **Code / scripts.** `src/s4_pairs.py`, `src/s4_fsecheck.py`; logs `cpu_pairs_1101668.log`,
  `cpu_fsecheck_1110571.log`.
- **Weights / artifacts.** FSE pool `models/s2r/fse_clean.parquet` (not copied).
- **Results.** Validation: 59 labelled pairs at similarity >= 0.5 (same label 0.525, i.e. ~random), 14 at >= 0.7, 3 at
  >= 0.9; 1,000 files per language, revealed member rate 0.49 in every language (train 0.50). Train-20k: 2,426 pairs
  at >= 0.5 with label agreement 0.694, 39 at >= 0.98 with agreement 1.000. FSE: 652,499 files (train split 553,041,
  test 99,458 over 5 languages); exact overlap with train 0, with validation 0.
- **What we learned.** No pair structure to exploit in validation. FSE is safe as an unlabelled pool.
- **Folder.** `experiments/E59_data_checks_pairs_fse/`

#### E60 - Offline distillation labels from the five helpers (kd20 / kd60)

- **Why.** Only the target may run at Stage 2, but the helpers can label extra files offline; the target then
  learns from more (soft) labels. Only a 73 MB labels file is shipped.
- **Methodology.** Pool: language-stratified 60,000 files from the clean FSE archive (12,000 per language). The 5
  shipped helpers score the pool; raw scores are z-scored on the train.csv selection rows (md5 % 33 == 0, never
  used to train any helper), averaged, and mapped to a probability by a logistic fit on those rows' labels. The
  target LoRA trains on train.csv + 20,000 (kd20) or 60,000 (kd60) soft-labelled files (BCE with soft targets),
  depth 1.0 for SC2-3b.
- **Code / scripts.** `src/s4_teach.py`, `scripts/sonic/run_teach.sh`; LoRA via `src/s2x_ref.py --extra`; logs
  `teach_1110623.log` (first attempt: KeyError 'lang'), `cpu_teachsave_1115559.log`, `x_t3_*.log`.
- **Weights / artifacts.** `models/s4/teach_60000.parquet` (73 MB) and `models/s4/teach_raw_*.npy` (Sonic copy
  `/scratch/25275311/s4/`) - not copied; adapters `models/s2r/x/t3_*.pt`; scores copied.
- **Results.** Teacher selection AUC: cl34 0.9218, ds33 0.9240, ds67 0.9142, qw14 0.9218, qw32 0.9247; **mean-z teacher
  0.9456**; pool mean p 0.252. Students (honest; AUC / S ranked): **SC2-3b kd20 0.906 / 0.634** (401 min, 12,663
  steps); SC2-3b kd60 0.913 / 0.627 (648 min, 20,000 steps); SC2-7b kd60 0.909 / 0.625; SmolLM2 kd60 0.902 / 0.621
  (from 0.587); Mellum kd60 0.750 / 0.422 (failed).
- **What we learned.** Distillation adds ~+0.02 on revealed rows and ~+0.01 on the LB (E62). The organiser has not
  ruled on it specifically: the helpers never run at Stage 2 and never score evaluation files.
- **Folder.** `experiments/E60_distillation_kd/`

#### E61 - Hidden-state probe on the target (bagged MLP)

- **Why.** A second, different target-only judge for the ensemble (organiser answer 3: fine).
- **Methodology.** Frozen target, `s2_extract.py` features: head (mean of the first 512 tokens) and mink (20%
  lowest-probability tokens) pools at 4 relative depths + 9 loss statistics; MLP bagged over 5 seeds; train.csv
  minus the md5 % 33 rows (early stopping on them); variants: + mean pool (`hmm`), 2,048-wide x 10 seeds (`w2k`),
  + revealed rows of the other md5 half (`vf0/1`). About 60 min.
- **Code / scripts.** `src/s4_probe.py`, `scripts/sonic/run_probe.sh`; logs `probe_p_*.log`.
- **Weights / artifacts.** Scores `models/s2r/x/p_*_val.npy` (copied); features `models/s2r/<model>_*` and
  `/scratch/25275311/s2r/` (not copied).
- **Results (honest; AUC / S).** SC2-3b 0.862 / 0.520; SC2-7b 0.864 / 0.549; Mellum 0.879 / 0.564; SmolLM2 0.820 /
  0.489. Variants within +-0.02 (e.g. SC2-3b hmm 0.521, w2k 0.493, vf1 0.537).
- **What we learned.** Weaker than the target LoRA but different; useful in the ensemble, and the most reliable
  judge on Mellum, whose LoRA training fails.
- **Folder.** `experiments/E61_target_hidden_probe/`

#### E62 - Target-only ensembles and their Kaggle check

- **Why.** Combine target-only judges; measure the result on the LB without and with the revealed labels.
- **Methodology.** Per-language rank average of score files from one target model (`s4_blend.py`). Kaggle files for
  all 5,000 rows built with `s4_mixsub.py` (honest = no label used; with labels = the 2,500 revealed rows replaced by
  their 0/1 labels, to show the leak).
- **Code / scripts.** `src/s4_blend.py`, `src/s4_mixsub.py`.
- **Weights / artifacts.** `submissions/stage2_target_only/sub_tonly_*.csv` (copied).
- **Results (honest S on revealed rows).** SC2-3b **kd20 + kd60 + d100 + probe 0.6631** (AUC 0.918; ~23 h of A100-40GB
  training: A ~290 min, B 401, C 648, probe ~60); + d75 0.6596; no distillation d100 + d75 + l1024r + probe 0.6402
  (~18 h); light kd20 + d100 + d75 + probe 0.6331 (~16 h); d100 + d75 + probe 0.6170. SC2-7b baseline + d100 + d75 +
  probe 0.6604; SmolLM2 d100 + baseline 0.5971; Mellum baseline + probe (30/70) 0.5932. Adding the target's raw
  loss / Min-K / zlib to the classifier: +0.01 at best. Best single judge per target: SC2-3b 0.634 (kd20), SC2-7b
  0.628 (d75), SmolLM2 0.621 (kd60), Mellum 0.564 (probe).
  Kaggle (2026-11-18): `sub_tonly_kd_honest` **0.63368 (honest)**; `sub_tonly_kd_withlabels` 0.85010 (inflated, labels
  pasted); `sub_tonly_pure_honest` (no distillation) **0.62421 (honest)**.
- **What we learned.** The target-only ceiling we reached is ~0.66 on revealed rows / ~0.63 on the LB, below the 0.75
  goal and below the helper mix (0.747 / 0.728). The best version needs ~23 h, too close to the 24 h limit; the
  single notebook that trains all judges at run time was not built.
- **Folder.** `experiments/E62_target_only_ensembles_kaggle/` (includes `final_notebook_docs/*.md`).

#### E63 - Training stability: stuck starts and the abort_below restart guard

- **Why.** Some LoRA runs never "take off" and end far worse; in an unattended 24 h run this must be caught.
- **Methodology.** Observation over the campaign: about 1 in 5 LoRA runs got stuck at the start (selection AUC
  0.57-0.63 at step 1,000 vs ~0.76 healthy). Guard: at the first evaluation (step 1,000), if selection AUC < 0.70,
  stop and restart with seed 100, 200, 300 (the last attempt runs without the check). Implemented as `abort_below`
  in `train_lora` and `train_lora_dp` (`src/s2_lora.py`), `--abort-below` / retries in `src/s2x_ref.py`, and wired
  into `src/s2x_stage2.py` (`abort_below=0.70 if attempt < 3 else None`, 2026-11-18). A restart costs ~1 h.
- **Code / scripts.** `src/s2_lora.py`, `src/s2x_stage2.py`, `src/s2x_ref.py`; table `stuck_start_table.csv`
  (generated from the Sonic logs).
- **Weights / artifacts.** -
- **Results.** In the 54 logged runs with a step-1,000 evaluation, 13 were below 0.70, all target runs (13 of 37);
  none of the 17 helper/ds67 runs (0.80-0.88). Several of the 13 had deliberately harsh settings (lr 1e-4,
  1,024 tokens on L40S) or were Mellum, which failed in every configuration. Healthy target runs read 0.72-0.80 at
  step 1,000. The guard has not been re-run inside the final notebook.
- **What we learned.** Stuck starts also happened on A100/H100 (e.g. SC2-7b 5 epochs, 0.600), so they are not only an
  L40S problem; a cheap early check is enough to catch them.
- **Folder.** `experiments/E63_stuck_start_guard/`

#### E64 - Kaggle T4 notebook: research methods on the target only

- **Why.** Test the literature's most promising target-only blocks (report `reports/Code LLM membership inference
  methods.md`: GDS gradients, SERSEM-style all-layer probes, attention features, CAMIA, ReCaLL, renaming) inside a
  Kaggle 2x T4 budget, using only the target and the competition files.
- **Methodology.** SC2-3b, one worker per GPU. Pass 1 (forward, eager attention, all hidden states): per layer three
  pooled vectors randomly projected to 1,024 dims - mean, entropy-weighted, SERSEM syntax-weighted (comments/TODO 10,
  strings 5, identifiers >= 8 chars 3, other code 1, punctuation/keywords 0.1); loss family (+ syntax-weighted loss,
  per-token-class loss); CAMIA loss-curve shape; attention entropy / previous-token / first-token mass per layer.
  Pass 2: ReCaLL with a same-language non-member prefix, and a repeat test. Pass 3: identifier renaming (v1, v2, ...).
  Pass 4: GDS - rank-4 LoRA on q_proj and v_proj of every layer (B = 0), one backward pass, statistics of each
  LoRA_B gradient (300 features). 132 scalars total. Data: 16,000-row stratified train.csv sample, 70% fit / 15% "es"
  (early stopping, layer selection) / 15% "st" (blend weight); revealed rows only reported. Per-layer probes, top-5
  layers ensembled; GBMs per scalar family; final blend 0.7 probes + 0.3 scalar families (weight chosen on st).
  In-notebook S uses novelty against the SERSEM / CalibratedProbs columns.
- **Code / scripts.** `src/s5_worker.py`, `src/s5_main.py`, `kaggle/build_s5_nb.py`,
  `kaggle/s5entry/alienx-target-only.ipynb` (private kernel `aifahim/alienx-target-only` v2), smoke notebook
  `kaggle/s5smoke/`.
- **Weights / artifacts.** None saved beyond outputs; `submissions/stage2_kaggle_target_only/` (log, per-method CSVs;
  copied). Research notes `research_notes/Code LLM membership inference methods/*.md` (copied).
- **Results (honest; AUC / TPR@1% / in-notebook S / LB).** final blend 0.788 / 0.118 / 0.438 / **0.44318**;
  SERSEM-style probe top-5 layers (mean 22/21/19/20, entropy 15) 0.781 / 0.086 / 0.420 / 0.43794; mean pooling only
  0.42685; entropy pooling only 0.42319; syntax pooling only 0.41096; GBM all scalars + GDS 0.38265; CAMIA 0.36047;
  loss family + syntax 0.33790; attention 0.34080; GDS 0.32543; ReCaLL + repeat 0.29942; renaming 0.29728. Run time
  4.4 h. Reference columns: SERSEM AUC 0.572, CalibratedProbs AUC 0.506.
- **What we learned.** In-notebook S tracks the LB closely, so the LB's novelty term likely uses SERSEM /
  CalibratedProbs-like references. Frozen-feature probes on 11k rows stay far below fine-tuning the target on 47k
  rows (0.624 LB, E62). Literature methods give diversity, not a step change.
- **Folder.** `experiments/E64_kaggle_t4_research_methods/`

#### E65 - Kaggle T4 notebook with a LoRA classifier on the target

- **Why.** Can the LoRA classifier be trained inside Kaggle's T4 budget?
- **Methodology.** Reuses E64's saved features; LoRA classifier on SC2-3b over both T4s (data parallel): all layers,
  256 tokens, rank 128, 2 epochs = 5,530 steps at 4.0 s/step (6.2 h), fp16 with loss scaling; trained on train.csv
  minus the es / st rows; blend weights chosen on st only. Total 6.5 h.
- **Code / scripts.** `src/s5_main.py` (LoRA stage), `src/s2_lora.py` (`train_lora_dp`), `kaggle/build_s5_nb.py`,
  `kaggle/s5lora/alienx-target-only-lora.ipynb` (private kernel `aifahim/alienx-target-only-lora` v2); quick
  variant `kaggle/s5loraquick/`.
- **Weights / artifacts.** `submissions/stage2_kaggle_target_only_lora/` (log, CSVs; copied).
- **Results (honest).** Selection AUC 0.7426 at step 1,000 (no stuck start), 0.8225 at the end of epoch 1, 0.8586 at
  step 5,530. LoRA alone AUC 0.866, TPR 0.277, in-notebook S 0.549, **LB 0.55815**. Final blend (0 probes, 0.2 scalar
  families, 0.8 LoRA) AUC 0.866, TPR 0.247, S 0.537, LB 0.54121.
- **What we learned.** On T4 the LoRA is limited by budget (256 tokens, 2 epochs) and stays below the A100 LoRA
  ensembles (0.624 LB); blend weights picked on a small fold were slightly worse than the LoRA alone.
- **Folder.** `experiments/E65_kaggle_t4_lora/`

### Phase 14 - Final checks (2026-11-18 to 11-22)

#### E66 - Kaggle check of the 0.747 mix, with and without pasted labels

- **Why.** Put the helper solution on the LB once, honestly, and measure (a) the leak and (b) the dependency on the
  target.
- **Methodology.** `s4_mixsub.py` builds CSVs for all 5,000 rows from the saved validation scores, exactly as the
  notebook fuses them (per-language rank average of 5 helpers + target SC2-7b LoRA). Three files: honest; with the
  2,500 revealed labels pasted in; helpers only (target removed).
- **Code / scripts.** `src/s4_mixsub.py`.
- **Weights / artifacts.** `submissions/stage2_main/*.csv` (copied).
- **Results.** `sub_main_honest` **0.72828 (honest)**; `sub_main_withlabels` 0.88990 (inflated: AUC ~0.99, novelty
  ~0.78 - a demonstration of leakage only); `sub_helpersonly_honest` 0.72341 (honest). Re-checked on Sonic: the honest
  file scores exactly 0.7467 on the revealed rows, so on the 2,500 unseen rows the mix is ~0.71 (inferred from the
  two numbers).
- **What we learned.** ~0.73 is the realistic expectation for new files, not 0.747. Removing the target costs only
  0.005 on the LB (0.72828 -> 0.72341), the same as on revealed rows (0.7467 -> 0.7408): almost all the signal comes
  from the helpers - the compliance risk under the dependency test.
- **Folder.** `experiments/E66_main_mix_kaggle_leak_check/`

#### E67 - Target-swap robustness of the six-judge mix

- **Why.** The Stage-2 target is unknown; how much does the mix depend on which model fills the target slot?
- **Methodology.** Replace the target judge in the 0.747 mix by other target LoRAs, by a failed Mellum training, or
  by pure noise; S with novelty against the SERSEM / CalibratedProbs columns (leaderboard-style, lower than the
  loss/Min-K/zlib version). Script and output file: not recorded in the repo (numbers supplied by the user).
- **Code / scripts.** Not recorded (inputs are the `*_val.npy` files of E47 / E57).
- **Weights / artifacts.** -
- **Results (honest, LB-style S).** helpers only 0.708; target SC2-7b 0.712; SmolLM2 0.706; SC2-3b 0.701; Mellum 0.700;
  Mellum failed training 0.674; pure noise in the target slot 0.692.
- **What we learned.** The mix is robust to the target choice (0.70-0.71 for any trained target) - and for the same
  reason it barely needs the target: even noise in the target slot keeps 0.692.
- **Folder.** `experiments/E67_target_swap_robustness/` (README only)

#### E68 - Simple average vs learned weights for the six judges

- **Why.** Equal weights were assumed; check whether learned weights help on unseen rows.
- **Methodology.** 30 stratified 50/50 splits of the 2,500 revealed rows: fit weights on one half, score the other.
  Methods: simple average; logistic-regression weights; grid search maximising S on the fit half; best single judge;
  simple average without one judge. S with novelty `(1 - k/2)` against the SERSEM / CalibratedProbs columns.
- **Code / scripts.** `src/s6_weights.py`.
- **Weights / artifacts.** Inputs `models/s2r/x/*_val.npy`.
- **Results (held-out half, mean +- sd).** **simple average 0.716 +- 0.017** (AUC 0.953, TPR 0.546); logistic weights
  0.709 +- 0.021; grid-search weights 0.689 +- 0.018 (beat simple average in 7% of splits, mean -0.027; chosen weights
  sd 0.10-0.16 per judge); best single judge 0.603 +- 0.035; dropping any judge 0.703-0.712.
- **What we learned.** With 2,500 rows, weights fit noise in the top-1% region (as in E18). Every judge helps. Decision:
  keep the simple average.
- **Folder.** `experiments/E68_weighting_test/`

#### E69 - Why 3 epochs: collected evidence

- **Why.** Justify the epoch count of the target judge (and helpers) in the paper.
- **Methodology.** Synthesis of existing runs; no new training.
- **Code / scripts.** -
- **Weights / artifacts.** -
- **Results.** SC2-3b all layers 3 vs 5 epochs: S 0.601 vs 0.600 (E57). SC2-7b 5 epochs got stuck: 0.445 (E57). Helper
  best checkpoints land at steps 5,942-8,000 of 8,913 (E47): selection AUC is flat in epoch 3. Team's earlier Kaggle
  T4 tests: 3 epochs 0.670 vs 2 epochs 0.603 (LB inflated by revealed rows but comparable with each other; E42).
  Honest re-runs: 5 epochs 0.534 vs 3 epochs 0.586 (E45). Time: ~4.4 h on an A100 for 3 epochs of SC2-7b.
- **What we learned.** 2 epochs under-train, more than 3 do not help (and can hurt honestly); with best-checkpoint
  selection an extra epoch is mostly wasted time.
- **Folder.** `experiments/E69_epoch_count_evidence/` (README only)

#### E70 - Post-hoc blend searches over saved submission files (2026-11-19 to 11-20)

- **Why.** Look for combinations of already-saved honest files (and, as research only, dev files) that do better on
  unseen rows.
- **Methodology.** Rank blends of saved CSVs (helper mix, helpers only, E46 m-runs, target-only ensembles, Stage-1 dev
  files), chosen by local CV, split-half searches (20 x 2 splits) or by "contamination-adjusted" estimates of
  unseen-row score; three search agents over ranked candidate lists. Scripts and logs: not in the repo; only the
  Kaggle submission descriptions survive (copied as `subs_2026-11-19_20.csv`).
- **Code / scripts.** Not recorded.
- **Weights / artifacts.** -
- **Results (LB).** Honest files only: `ens_trackA_insample_best4` (main_honest + helpers_only + m_sc3b_C + tonly_kd,
  local CV 0.7346) 0.72936; `mainheavy` (0.80 main_honest + 0.20 m_smol17_C) 0.73084; `ens_trackB_strict` (m_sc3b_C +
  m_sc3b_B + tonly_pure) 0.70047 and `_lenient` (with tonly_kd) 0.70370; weighted `wens_B_*` 0.70126-0.71100;
  stacked L2-logistic over 7 target-side files 0.69160. Note: the "strict" track still contains the E46 m-runs, which
  include CodeLlama-34B / Qwen-32B reference adapters. Research files that contain a dev file trained on the public
  validation labels (inflated, not Rule 5.d safe, per their descriptions): `ens3_chunk_honest_k2` (z1_cl08 +
  helpers_only) 0.78312; `ens2` (b2_ql10 + main_honest) 0.76920; `ens1` (b2_ql10 + helpers_only) 0.76807; chunk2 picks
  0.74157-0.75336; `ens_c3_size2/3/4` 0.73332-0.73781.
- **What we learned.** No honest blend beat the plain 0.747 mix on the LB (0.72828) by more than noise (0.73084 at
  best). The higher numbers all contain leaked dev files.
- **Folder.** `experiments/E70_posthoc_blend_search/`

---

## 6. Key lessons

1. **Standard membership attacks are near random on this benchmark.** Loss, Min-K%, Min-K%++, zlib, reference ratios
   and verbatim extraction give AUC 0.51-0.61 and S 0.20-0.31 on every target we tried (E01-E08, E53). A
   label-calibrated combiner of the target's own signals only reaches 0.30-0.35, ~0.05-0.08 above a length-only floor
   (E53); with gradients, FFN activity, FSD and clean references 0.389 (E56).
2. **Supervision on model internals is the only lever that worked**, in this order of strength: frozen-activation
   probes (E10, E14, E61), probes on fine-tuned backbones (E16, E26), LoRA classifiers fine-tuned on train.csv
   (E15, E47, E57), and ensembles of different strong models (E25, E49). This matches the literature review
   (`reports/Code LLM membership inference methods.md`).
3. **Labels and capacity were the step changes; most other knobs were noise.** 2.5k -> 20k -> 49k rows took probe AUC
   0.738 -> 0.843 -> 0.870 (E10-E14); LoRA rank 16 -> 64 + MLP targets 0.841 -> 0.913 (E26); all layers instead of half
   took the SC2-3b target judge 0.514 -> 0.601 (E57). Seeds, rank 16 vs 128, learning rate, 256 tokens, hard negatives,
   preprocessing moved S by about the seed noise (+-0.013, E48).
4. **More data only helps from the same data-generating process.** +300k FSE-2026 rows cost -0.099 AUC (E30); the same
   pool used as unlabelled text for distillation from strong teachers helped (+0.02, E60).
5. **The public leaderboard was contaminated by the revealed labels.** It scores all 5,000 rows including the 2,500
   revealed ones (labels alone: 0.68209, E44). Every recipe trained on the revealed rows looked ~0.14 better than it
   was (E45); "more epochs" was a leak artifact. Pasting the labels into an honest file lifts 0.728 to 0.890 (E66).
   Evaluate on held-out rows only; report LB numbers with their provenance.
6. **Local proxies leak when a component touches the scoring rows.** The 2,500-row novelty probe read AUC 1.000 on its
   own training rows, `valtrain` 0.9729 (E17, E23). Honestly cross-fitted, the novelty probe lowers S by ~0.02 (E38).
7. **TPR@1%FPR is the bottleneck and it is very noisy.** S_novelty ~ TPR@1%FPR here (96.8% of members are caught by no
   reference attack). On 2,500 rows the threshold rests on ~13-25 negatives: seed swings of ~0.05 (E22), wrong-sign
   single-seed comparisons (E33), and weight searches that fit noise (E18, E68). Use OOF over 51.5k rows (E39),
   several seeds, and simple averages.
8. **AUC and TPR@1% often move in opposite directions, and val AUC mis-ranks components** (fusion vs ft2, Qwen-32B,
   ft3 vs ft4, E17, E24, E26). Judge a component inside a re-fitted ensemble, not alone and not by correlation.
9. **Token selection beats averaging.** Min-K%-style selection of the 20% least-expected tokens, applied to
   activations instead of loss, gave the best Stage-1 component (E28); averaging 2,048 tokens hurt (E21). For loss
   attacks, longer context dilutes (E05); for fine-tuned backbones with selection, it helps (E28, E33).
10. **Membership here is training influence, not regurgitation** (verbatim extraction AUC 0.51, E08), and a lot of the
    learnable signal is shared across code models: Mellum-4B predicts StarCoder2 membership at 0.85 AUC (E19), and
    small code models or CodeLlama-34B detect membership without the target (E55). This is exactly what the
    dependency test forbids relying on.
11. **Compliance and score pulled in opposite directions in Stage 2.** The best honest pipeline (0.747 on revealed rows,
    0.728 on the LB) gets almost all of its signal from five pre-trained helpers; without the target it keeps 0.741 /
    0.723 (E49, E66) and with noise in the target slot 0.692 (E67). The strictly target-only pipeline reached 0.663 /
    0.634 (E62); the calibrated-attack design that passes the dependency test by construction only 0.389 (E56).
12. **Engineering lessons for unattended runs.** Write a valid submission early and overwrite it; plan from measured
    throughput; derive every shape from the config; guard against stuck LoRA starts (13 of 37 logged target runs,
    E63); keep every checkpoint and sync it (E15 lost three); rehearse end to end on the target hardware class (E52:
    a 40 GB A100 is not enough for the helper mix; L40S runs of SC2-7b / Mellum failed to learn, E57).

## 7. Glossary

| term | meaning |
|---|---|
| member / non-member | file with / without an exact duplicate in both The Stack v1 and v2 (labels derived from The Heap) |
| target model | the model whose training data we infer; Stage 1: StarCoder2-3b; Stage 2: undisclosed "decoder only causal language model of a similar size" |
| Stage 1 / Stage 2 | Kaggle CSV leaderboard / re-execution of the notebook against an undisclosed target and new files (final ranking) |
| revealed rows | the 2,500 validation rows whose labels were published; the other 2,500 are hidden |
| honest | no component trained or tuned on the rows being scored |
| inflated | a score that benefits from the revealed labels (trained on them or pasted in) |
| S | `1/2 (AUC + S_novelty)`, the competition metric |
| S_novelty | members caught at 1% FPR, each weighted by `1 - k_i/N` (k_i reference attacks also catch it), normalised by the total member weight |
| TPR@1%FPR | share of members above the threshold that admits 1% of non-members |
| reference attacks | the attacks that define novelty; ours: loss, Min-K% 20, Min-K%++ 20, zlib on SC2-3b (N=4), or the SERSEM and CalibratedProbs columns (N=2) |
| loss / neg_loss | mean token negative log-likelihood; its negative is the attack score |
| Min-K% | mean of the lowest k% token log-probs (k = 20%) |
| Min-K%++ | Min-K% on per-position z-scores of the token log-prob against the model's own vocabulary distribution |
| zlib | loss normalised by the zlib-compressed length of the text |
| cross-scale difference | `L_3b(x) - L_15b(x)`; a file the larger same-family model fits much better is likely a member |
| FSD | Fine-tuned Score Deviation: fine-tune the target briefly on known non-members and use the change in loss scores |
| probe | small classifier (logistic regression or MLP) on pooled hidden states |
| head / mean / mink pools | mean of hidden states over the first 512 tokens / over all tokens / over the 20% lowest-probability tokens |
| selective pooling (sel) | mean + mink20 pooling over a 2,048-token window (E28) |
| nov / novelty probe | the E10 probe trained on the 2,500 revealed rows, used as the "high-novelty" Stage-1 component |
| valtrain | probe trained on train.csv + the 2,500 revealed rows (E23) |
| ft2 / ft3 / ft4 / ft6 | probes on fine-tuned StarCoder2-15b backbones (rank-16 ckpt-2500; rank-64 ckpt-3000 / 4000 / final) |
| fusion | probe on concatenated frozen + fine-tuned 15b features (E17) |
| qwft / qw3 / qwctx / qwl | Qwen2.5-Coder-32B QLoRA fine-tune / probe on it at 512 tokens / at 2,048 tokens / fine-tune at 2,048 tokens |
| LoRA | low-rank adapter, `y = Wx + (alpha/r) B A x`, W frozen |
| QLoRA | LoRA on a 4-bit (NF4) quantised base model |
| rsLoRA | LoRA scaled by `alpha / sqrt(r)` instead of `alpha / r` |
| depth | fraction of the decoder layers kept for the LoRA classifier (0.5 = first half) |
| judge | one scorer in the Stage-2 ensemble (a model + its trained head) |
| helper | one of the five public code models with a pre-trained LoRA head shipped in the package (cl34, qw32, qw14, ds33, ds67) |
| cl34 / qw32 / qw14 / ds33 / ds67 / q35_27 / sc15 | CodeLlama-34B / Qwen2.5-Coder-32B / -14B / DeepSeek-Coder-33B / -6.7B / Qwen3.5-27B / StarCoder2-15B |
| sc3b / sc7b / mel4b / smol17 / smol3 | StarCoder2-3b / StarCoder2-7b / Mellum-4b-base / SmolLM2-1.7B / SmolLM3-3B (target stand-ins) |
| selection rows | train rows with `md5(sample_id) % 33 == 0` (1,518), used only to pick the best checkpoint |
| per-language rank fusion | rank each judge's scores within each language, divide by n_l, average the ranks |
| kd20 / kd60 | target LoRA trained on train.csv + 20k / 60k FSE files with soft labels from the helper teacher |
| vf0 / vf1 | runs that also train on the revealed rows of one md5 half and are scored on the other half |
| ps10 | self-training with 10% + 10% confident pseudo-labels on the evaluation files |
| stuck start | a LoRA run whose selection AUC at step 1,000 is far below normal (< 0.70) and never recovers |
| abort_below | the restart guard: stop and re-seed if the first selection AUC is below 0.70 |
| dependency test | organiser's rule: the pipeline must not detect membership with the target model removed |
| Rule 5.d | the membership signal must be derived from the target model; lookups and corpus matching banned |
| Sonic | UCD GPU cluster used for all heavy runs |
| LB | Kaggle public leaderboard (all 5,000 validation rows) |
| OOF | out-of-fold predictions from k-fold cross-validation |
| GBM | gradient-boosted trees (sklearn HistGradientBoostingClassifier) |
| GDS | LoRA-gradient attack from the literature: statistics of the LoRA_B gradients after one backward pass, fed to a classifier |
| CAMIA | loss-trajectory (loss-curve shape) features |
| ReCaLL | change in loss when a fixed non-member prefix is prepended |
| SERSEM | 2026 Poisoned Chalice winner: token-class-weighted logits + all-layer activation probes |
| FSE-2026 | the previous edition's dataset (652,499 labelled files) |
| The Heap | dataset of code files with duplicate flags against The Stack, source of the labels |
