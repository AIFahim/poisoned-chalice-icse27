# General (non-code) LLM pretraining-data membership inference: state of the art, 2024-2026

Scope: attacks that probe the target model itself (logits, generations, hidden states, gradients), not attacks that match text against datasets. Emphasis is on hard settings with the same distribution and deduplication. Numbers are as reported by the authors unless noted. Items marked [unverified] come from background knowledge and were not re-checked against the primary source in this session.

## Q1. What are the strongest recent methods, and what do they report?

### Takeaway
On same-distribution, deduplicated Pile data, every reference-free scalar score sits at about 0.50-0.59 AUC. Min-K%++ averages 52.4-58.7 AUC on MIMIR across Pythia 160M-12B, and the reference-model attack (Ref) matches it. Larger gains come from methods that combine many signals or use a calibration set: CAMIA (p-value fusion or logistic regression over per-token-loss-trajectory features), supervised probes (LUMIA, G-Drift), and fine-tuning or reference tricks (FSD, LiRA). Even these drop to about 1% TPR at 1% FPR on the hardest MIMIR split (13-gram, 0.8).

### Cited Findings

**Min-K%++** (Zhang et al., arXiv 2404.02936, v4 Feb 2025; reportedly ICLR 2025 [venue unverified])
- Per-token score = (log p(x_t|x_<t) - mu) / sigma, where mu and sigma are the mean and standard deviation of log p(z|x_<t) under the model's own next-token distribution. The sequence score averages the lowest k% of token scores. Needs grey-box access: the full logits/vocabulary distribution, but no weights or gradients. — [arXiv html 2404.02936](https://arxiv.org/html/2404.02936)
- WikiMIA AUROC, averaged over Mamba-1.4B, Pythia-6.9B and LLaMA-13B/30B/65B, at lengths 32/64/128: Min-K%++ 78.3/78.6/77.2 vs Min-K% 67.8/66.3/71.0. That is +10.5, +12.3 and +6.2 points. — [arXiv html 2404.02936](https://arxiv.org/html/2404.02936)
- WikiMIA TPR@5%FPR (average): Min-K%++ 22.6/25.2/24.9 vs Min-K% 20.7/19.7/22.1. — [arXiv html 2404.02936](https://arxiv.org/html/2404.02936)
- MIMIR AUROC, averaged over 7 subsets, for Pythia 160M/1.4B/2.8B/6.9B/12B:
  - Min-K%++: 52.4/54.1/55.3/57.0/58.7
  - Min-K%: 52.6/53.6/54.2/55.2/55.9
  - Ref: 52.2/54.6/55.6/57.4/58.7
  - The gain grows with model size. — [arXiv html 2404.02936](https://arxiv.org/html/2404.02936)
- MIMIR TPR@5%FPR (average), same five models:
  - Min-K%++: 8.4/9.6/10.4/12.0/12.6
  - Min-K%: 7.6/9.0/9.4/10.5/11.2
  - Ref: 8.1/6.4/6.9/7.4/8.4 — [arXiv html 2404.02936](https://arxiv.org/html/2404.02936)

**CAMIA: Context-Aware MIA** (Chang et al., arXiv 2409.13745, v2 Sep 2025; code: github.com/changhongyan123/context_aware_mia)
- Features are built from the per-token loss sequence:
  - token-diversity-calibrated loss
  - cut-off loss (first T' = 200-300 tokens)
  - loss drop when the input is repeated once or twice (repeat-prefix)
  - slope of a linear fit to the loss curve
  - approximate entropy and Lempel-Ziv complexity of the loss sequence
  - fraction of tokens below fixed or adaptive thresholds
- Main variant: each feature becomes an empirical p-value against a non-member calibration set (30% of non-members), and the p-values are fused with Edgington's or George's method.
- Appendix variant: logistic regression with per-group PCA, trained on labelled members and non-members.
- Needs per-token loss only (black-box logits) and no reference model. — [arXiv html 2409.13745v2](https://arxiv.org/html/2409.13745v2)
- TPR@1%FPR on Pythia-deduped 2.8B, MIMIR (Table 1; the split appears to be 7-gram/0.2, inferred from Table 2):

  | Domain | CAMIA (George) | LOSS | Min-K% | Min-K%++ |
  |---|---|---|---|---|
  | ArXiv | 32.00 | 14.94 | 20.11 | 5.20 |
  | GitHub | 61.33 | 39.84 | 40.64 | 31.91 |
  | PubMed | 19.94 | 18.20 | 19.45 | 10.44 |
  | HackerNews | 5.56 | 1.06 | 0.84 | 1.43 |
  | Pile-CC | 6.76 | 4.77 | 4.56 | 2.87 |
  | Wikipedia | 13.56 | 12.37 | 11.53 | 10.24 |
  | DM Math | 20.63 | 12.70 | 46.83 | 17.94 |

  [arXiv html 2409.13745v2](https://arxiv.org/html/2409.13745v2)
- Table 6, Pythia-deduped 2.8B, AUC / TPR@1%FPR:
  - ArXiv: Edgington 0.81/25.89; LR+PCA (supervised) 0.81/32.89; best baseline Min-K% 0.75/20.63
  - DM Math: LR+PCA 0.95/72.22 vs Min-K% 0.92/54.60
  - GitHub: LR+PCA 0.91/64.57 vs Zlib 0.90/42.02
  - PubMed: LR+PCA 0.82/26.72 vs Min-K% 0.78/20.09
  - HackerNews: about 0.60/4.5
  - Pile-CC: about 0.54-0.55, 2.7-6.9 TPR

  [arXiv html 2409.13745v2](https://arxiv.org/html/2409.13745v2)
- The paper says the 13-gram/0.8 MIMIR split is so hard that most methods are near random, at about 1% TPR@1%FPR. The 13-gram/0.2 split is easier. — [arXiv html 2409.13745v2](https://arxiv.org/html/2409.13745v2)
- Pythia-70M: TPR@1%FPR rises from 6.69% (LOSS) to 23.37% (3.35x); Min-K% gets 12.23%. GPT-Neo-125M: 9.4% to 28%. — [arXiv pdf 2409.13745](https://arxiv.org/pdf/2409.13745); [Brave research page](https://brave.com/research/camia/)

**ReCaLL** (Xie et al., EMNLP 2024, arXiv 2406.15968)
- Score is the relative change in log-likelihood when the target is prefixed with non-member text. Members show a larger drop. It works "even with random and synthetic prefixes" and claims state of the art on WikiMIA, with ensembles improving it further. — [arXiv 2406.15968](https://arxiv.org/abs/2406.15968)
- ReCaLL needs some known non-member prefixes, which is a weak labelled-data requirement. — [EM-MIA abstract, arXiv 2410.07582](https://arxiv.org/abs/2410.07582)

**EM-MIA** (Kim et al., EACL 2026, arXiv 2410.07582)
- Alternates via expectation-maximization between prefix-effectiveness scores and membership scores, with no labelled non-members.
- Introduces the OLMoMIA benchmark with controlled overlap and difficulty.
- Best when distributions are clearly separable. The authors report failure cases under near-identical member/non-member distributions. — [arXiv 2410.07582](https://arxiv.org/abs/2410.07582)

**PETAL** (He et al., USENIX Security 2025, arXiv 2502.18943)
- Label-only: sees generated text, not logits. Uses per-token semantic similarity between the generated and true tokens to approximate token probabilities, then computes a perplexity.
- Claimed comparable to logit-based attacks on WikiMIA and MIMIR across five open LLMs. The appendix includes a deduplicated-model setting on two MIMIR subsets. — [arXiv 2502.18943](https://arxiv.org/abs/2502.18943); [pdf](https://arxiv.org/pdf/2502.18943)

**Infilling Score** (Raoof et al., ICLR 2025)
- Uses non-causal (bidirectional-context) token likelihoods, computed from a causal LM via Bayes' rule. A ratio statistic keeps the cost independent of vocabulary size.
- Reports gains over Min-K% and Min-K%++ on WikiMIA (7 models) and higher AUC than reference-free methods on MIMIR. Builds a post-Llama-3 benchmark. — [ICLR 2025 poster](https://iclr.cc/virtual/2025/poster/30693); [NSF PAR](https://par.nsf.gov/biblio/10599142-infilling-score-pretraining-data-detection-algorithm-large-language-models)

**FSD: Fine-tuned Score Deviation** (Zhang, Zhang, Jing, Wei, arXiv 2410.10880, v2 Mar 2025)
- Fine-tunes the target model on a small set of known non-members from the same domain, then measures how much each sample's perplexity or Min-K% score shifts. Non-member scores drop more.
- Needs the weights (white-box fine-tuning) plus unlabeled same-domain non-members.
- Claims significant AUC gains. Exact numbers were not retrieved; one oft-quoted figure is a WikiMIA AUC jump from about 0.62 to 0.91 [unverified]. — [arXiv 2410.10880](https://arxiv.org/abs/2410.10880)

**N-gram coverage attack** (Hallinan et al., arXiv 2508.09603, Aug 2025, rev. Apr 2026)
- Text-only black-box. Samples many continuations from a prefix and scores n-gram coverage or longest common substring against the true suffix.
- Beats other black-box methods and matches some white-box ones. Performance scales with the number of samples. GPT-4o-era models appear more resistant. — [arXiv 2508.09603](https://arxiv.org/abs/2508.09603); [HF papers](https://huggingface.co/papers/2508.09603)

**SimMIA** (Yi & Li, arXiv 2601.11314, Jan 2026)
- Text-only black-box sampling and scoring. Introduces WikiMIA-25 for modern proprietary LLMs.
- Claimed comparable to baselines that use internal model information. No numbers on the abstract page. — [arXiv 2601.11314](https://arxiv.org/abs/2601.11314)

**AutoMIA** (Tran, Kotevska, Xiong, TMLR 2026, arXiv 2603.19375)
- LLM agents search for new MIA signal computations tailored to a target model and dataset. Reports up to +0.18 absolute AUC over existing MIAs. Benchmarks are not listed on the abstract page. — [arXiv 2603.19375](https://arxiv.org/abs/2603.19375)

**Strong MIAs at scale: LiRA with reference models** (Hayes, Shumailov, Choquette-Choo, Jagielski, Kaissis, Nasr et al., NeurIPS 2025, arXiv 2505.18773)
- Trains many GPT-2-architecture reference models (10M-1B parameters) on more than 20B C4 tokens.
- Strong attacks succeed, but AUC stays below 0.7 in practical settings. Many per-sample decisions are statistically indistinguishable from a coin flip because of training randomness. Duplicates do not significantly change average success. — [arXiv 2505.18773](https://arxiv.org/abs/2505.18773); [pdf](https://arxiv.org/pdf/2505.18773)

**Older or other methods (brief)**
- Not re-verified this session; the IDs are from background knowledge [unverified]:
  - Min-K% Prob: Shi et al., ICLR 2024, arXiv 2310.16789; introduced WikiMIA
  - Neighbourhood attack: Mattern et al., ACL Findings 2023
  - MoPe (parameter-perturbation, white-box): Li et al., arXiv 2310.14369
  - DE-COP (multiple-choice verbatim-vs-paraphrase quiz, black-box): Duarte et al., ICML 2024, arXiv 2402.09910
  - SaMIA (sampling-based pseudo-likelihood, text-only): Kaneko et al., arXiv 2404.11262
  - DC-PDD (cross-entropy divergence from a reference corpus's token frequencies; PatentMIA benchmark): Zhang et al., EMNLP 2024, arXiv 2409.14781
  - PAC (polarized augment calibration): Ye et al., ACL Findings 2024, arXiv 2405.11930
  - Con-ReCall (contrastive member and non-member prefixes): Wang et al., COLING 2025, arXiv 2409.03363
  - SPV-MIA (self-prompt reference for fine-tuned LLMs): Fu et al., NeurIPS 2024, arXiv 2311.06062
  - Tag&Tab (keyword-tagged token log-likelihoods): Antebi et al., arXiv 2501.08454
  - Puerto et al., "Scaling Up Membership Inference" (document/collection-level aggregation): NAACL Findings 2025, arXiv 2411.00154
- Only the IDs carry the [unverified] mark. Their headline numbers were not retrieved, so they are listed under Gaps.

### Inferences
- In the dedup Pythia/MIMIR regime, the per-example ranking of single scalar attacks is roughly Ref ≈ Min-K%++ > Min-K% > LOSS/Zlib. All are within a few AUC points of each other and of 0.5, except on GitHub and DM Math.
- At 1% FPR, the most useful signals are not mean log-likelihood. They are the shape of the per-token loss curve (slope, early cut-off loss, low-loss token counts), the response to repetition or prefixing (ReCaLL, CAMIA repeat-prefix), and model-response-to-perturbation signals (FSD, MoPe, G-Drift).
- Min-K%++ is weak at low FPR on MIMIR 7-gram/0.2 in CAMIA's table: 5.20 vs LOSS 14.94 on ArXiv. Good AUC does not imply good TPR at low FPR.
- Methods that fuse many weak signals with a small labelled set (CAMIA LR+PCA, dataset inference, LUMIA, G-Drift) consistently beat any single score. This is the most transferable lesson for a setting where labelled member/non-member examples exist.

### Gaps
- Exact headline numbers were not retrieved for:
  - ReCaLL, Con-ReCall, DC-PDD, PAC, SaMIA, DE-COP, MoPe, SPV-MIA, Tag&Tab, PETAL, Infilling Score, N-gram coverage, SimMIA, EM-MIA (OLMoMIA) and AutoMIA
  - Infilling Score on MIMIR at TPR@1%FPR
  - FSD on WikiMIA (the 0.62 to 0.91 AUC figure is unverified)
- CAMIA's 13-gram/0.8 tables (Tables 9-10) were not extracted beyond the authors' statement that results are about 1% TPR.
- Venues are unconfirmed for Min-K%++ (ICLR 2025?) and CAMIA (EMNLP 2025?).

## Q2. Which papers show that LLM pretraining MIAs are near random without distribution shift, and what do they recommend?

### Takeaway
Duan et al. (COLM 2024), Das/Zhang/Tramèr (blind baselines), Meeus et al. (SaTML 2025 SoK) and Maini et al. (dataset inference) together show that most reported success came from member/non-member distribution shift. On IID Pile splits against deduplicated Pythia, MIAs score about 0.50-0.58 AUC. Their recommendations: evaluate on random or IID splits or canaries, compare against blind baselines, and switch to set-level dataset inference that aggregates many weak MIA features with a learned linear model and a statistical test.

### Cited Findings

**Duan et al., "Do Membership Inference Attacks Work on Large Language Models?"** (Duan, Suri, Mireshghallah, Min, Shi, Zettlemoyer, Tsvetkov, Choi, Evans, Hajishirzi; COLM 2024; arXiv 2402.07841)
- Introduces the MIMIR benchmark and code (iamgroot42/mimir). Targets are Pythia models of 160M-12B trained on the Pile.
- MIAs "barely outperform random guessing for most settings." Causes: a huge dataset, few epochs, and a fuzzy member/non-member boundary. Apparent successes come from temporal distribution shift. — [arXiv 2402.07841](https://arxiv.org/abs/2402.07841)
- The default non-member decontamination is 13-gram overlap at ≤80%. — [arXiv html 2402.07841v2](https://arxiv.org/html/2402.07841v2)
- Table 1 AUC on Pythia-dedup (LOSS / Ref / Min-K% / Zlib / Neighbour):

  | Domain | Model | LOSS | Ref | Min-K% | Zlib | Neighbour |
  |---|---|---|---|---|---|---|
  | Wikipedia | 12B | .516 | .579 | .517 | .524 | .520 |
  | GitHub | 12B | .678 | .559 | .683 | .690 | .660 |
  | GitHub | 2.8B | .707 | .657 | .708 | .717 | .698 |
  | Pile-CC | 12B | .516 | .582 | .521 | .517 | .514 |
  | PubMed Central | 12B | .506 | .559 | .512 | .506 | .497 |
  | ArXiv | 12B | .527 | .555 | .530 | .521 | .519 |
  | DM Math | 12B | .485 | .512 | .495 | .481 | .475 |
  | HackerNews | 12B | .518 | .565 | .533 | .512 | .515 |
  | Full Pile | 12B | .513 | .558 | .521 | .515 | .511 |

  "MIA methods perform near random (<.6)" except on GitHub. — [arXiv html 2402.07841v2](https://arxiv.org/html/2402.07841v2)
- Stricter n-gram thresholds, which sharpen the shift, inflate scores: Wikipedia LOSS goes from .516 to .666 and GitHub Zlib from .690 to .908.
- Temporal Wikipedia (shifted) on 12B: LOSS .680, Ref .796, Min-K% .719.
- Average 7-gram overlap between non-members and training data: 32.5% Wikipedia, 39.3% ArXiv, 41.0% PubMed, 76.9% GitHub. — [arXiv html 2402.07841v2](https://arxiv.org/html/2402.07841v2)

**Das, Zhang, Tramèr, "Blind Baselines Beat Membership Inference Attacks for Foundation Models"** (arXiv 2406.16201; DATA-FM @ ICLR 2025 and IEEE DLSP 2025)
- Model-free "blind" classifiers beat the best published MIA on all 8 evaluation datasets:

  | Dataset | Metric | Best MIA | Blind |
  |---|---|---|---|
  | WikiMIA | AUC | 83.9 | 99.0 |
  | WikiMIA | TPR@5%FPR | 43.2 | 94.7 |
  | BookMIA | AUC | 88.0 | 91.4 |
  | Temporal arXiv | AUC | 74.5 | 75.3 |
  | arXiv (all vs 1 month) | TPR@1%FPR | 5.9 | 10.6 |
  | arXiv (1 month vs 1 month) | TPR@1%FPR | 2.5 | 2.7 |
  | Gutenberg | TPR@1%FPR | 18.8 | 55.1 |
  | LAION-MI | TPR@1%FPR | 2.5 | 8.9 |

  [arXiv html 2406.16201v2](https://arxiv.org/html/2406.16201v2)
- Recommendations: drop the shifted datasets; evaluate on models with clean random splits (the Pile, random subsets of DataComp/DCLM); always compare against blind baselines; developers should release IID splits. — [arXiv html 2406.16201v2](https://arxiv.org/html/2406.16201v2)

**Meeus, Shilov, Jain, Faysse, Rei, de Montjoye, "SoK: Membership Inference Attacks on LLMs are Rushing Nowhere (and How to Fix It)"** (SaTML 2025, arXiv 2406.17975)
- A model-less bag-of-words classifier shows that all 6 post-hoc datasets have strong distribution shift.
- Recommendations: randomized test splits, injected random canaries, randomized fine-tuning, post-hoc control methods, and guidance for sequence-level vs document-level MIA benchmarking.
- Also notes that MIMIR's original random Pile split had member/non-member overlap, and that exact-dedup decontamination is imperfect. — [arXiv 2406.17975](https://arxiv.org/abs/2406.17975); [pdf](https://arxiv.org/pdf/2406.17975)

**Maini, Jia, Papernot, Dziedzic, "LLM Dataset Inference: Did you train on my dataset?"** (arXiv 2406.06443; NeurIPS 2024 [venue unverified])
- Min-K% gets about 0.7 AUC on WikiMIA but about 0.5 on IID Pile Wikipedia train vs validation with Pythia, and about 0.4 on ArXiv and OpenWebText2. Swapping the Wikipedia train and validation sets also gives about 0.7, which shows the signal is temporal shift. — [arXiv html 2406.06443](https://arxiv.org/html/2406.06443)
- No single MIA works across Pile subsets. — [arXiv html 2406.06443](https://arxiv.org/html/2406.06443)

**CheckMIABench** (Wang, Wang, Li, Neel, arXiv 2606.17464, Jun 2026)
- Builds same-distribution benchmarks from training data seen before vs after a fixed checkpoint of Pythia/OLMo (70M-7B).
- Re-evaluates about six published attacks and releases the pandora_llm library. Numbers are not on the abstract page. — [arXiv 2606.17464](https://arxiv.org/abs/2606.17464)

**Hayes et al. (NeurIPS 2025)**: even LiRA with many reference models stays below 0.7 AUC in practical pretraining settings. — [arXiv 2505.18773](https://arxiv.org/abs/2505.18773)

### Inferences
- In this regime, per-example MIA AUC of about 0.55-0.6 is the realistic ceiling for single scores on large-scale dedup pretraining (MIMIR 13-gram/0.8). Higher numbers almost always mean the benchmark has a shift.
- If the target task's member/non-member sets were built differently (time, source, formatting), a blind classifier on text features is a necessary sanity baseline.

### Gaps
- CheckMIABench's results tables were not retrieved.
- Duan et al.'s Table 11 (TPR at low FPR) was not retrieved.

## Q3. Which methods train a supervised attack on labelled member/non-member examples, and what do they gain?

### Takeaway
Supervised aggregation is now the main way to extract signal in hard settings:
- Dataset inference: a linear model over 52 MIA features plus a t-test.
- CAMIA LR+PCA: logistic regression on loss-trajectory features.
- LUMIA: linear probes on hidden states, with +15.71 average AUC points reported.
- G-Drift: logistic regression on drift features after a gradient step.

Per-example gains are moderate. Set-level aggregation turns weak signal into decisive tests.

### Cited Findings
- **Dataset inference (Maini et al.)**
  - Stage 1: 52 features. These cover loss/perplexity, Min-K%, perturbation scores (whitespace, synonym, typo, deletion, case), DetectGPT-style scores, reference-model ratios (SILO, TinyStories-33M/1M, Phi-1.5) and the zlib ratio.
  - Stage 2: a linear regressor trained on labelled suspect-A (label 0) vs validation-A (label 1) for 1000 updates, with outlier clipping.
  - Stage 3: a t-test on held-out B splits of up to 1000 samples, repeated over 10 seeds, with combined p-values.
  - Results: Pythia-12B with 1000 points gets p < 0.1 on all 20 Pile subsets. More than half the subsets work with about 100 points. No false positives on validation-vs-validation (500/500) splits. Larger models leak more.
  - No per-example AUC is reported for the learned aggregator.
  - [arXiv html 2406.06443](https://arxiv.org/html/2406.06443)
- **CAMIA logistic regression + PCA (supervised, labelled members and non-members)**, Pythia-deduped 2.8B, AUC / TPR@1%FPR:
  - ArXiv: 0.81/32.89 vs the unsupervised p-value fusion at 0.81/25.89
  - DM Math: 0.95/72.22 vs 0.83/24.92
  - PubMed: 0.82/26.72 vs 0.79/13.14
  - GitHub: 0.91/64.57 vs 0.90/60.21
  - No gain on HackerNews (0.60) or Pile-CC (0.54). — [arXiv html 2409.13745v2](https://arxiv.org/html/2409.13745v2)
- **LUMIA** (Ibanez-Lissen et al., arXiv 2411.19876; ESORICS 2025)
  - Trains a linear probe on each layer's hidden states, using labelled members and non-members, and picks the best layer by AUC. White-box: activations are needed.
  - Reports +15.71% average AUC over previous techniques in unimodal settings.
  - Analyses layer-wise signal, model size, n-gram and temporal dataset bias, and deduplicated models.
  - [arXiv 2411.19876](https://arxiv.org/abs/2411.19876); [pdf](https://arxiv.org/pdf/2411.19876)
- **G-Drift MIA** (Ranjan, Grover, Lin, Polyzou, arXiv 2604.00419, Apr 2026; ICPR 2026)
  - White-box. Takes one gradient-ascent step on the candidate, then measures changes in logits, hidden activations and projections onto fixed feature directions.
  - A lightweight logistic classifier is trained on these drift features.
  - Claims to substantially beat confidence-, perplexity- and reference-based attacks. No numbers on the abstract page.
  - [arXiv 2604.00419](https://arxiv.org/abs/2604.00419)
- **FSD** uses unlabeled same-domain non-members for fine-tuning rather than labels; see Q1. — [arXiv 2410.10880](https://arxiv.org/abs/2410.10880)
- **AutoMIA** tailors signal computations to a configured target model and dataset, which implies access to labelled data for search. — [arXiv 2603.19375](https://arxiv.org/abs/2603.19375)

### Inferences
- Labelled data is used in three ways:
  - (a) Learned fusion of many scalar MIA scores (dataset inference, CAMIA LR). Cheap, black-box.
  - (b) Probes on internal activations (LUMIA). White-box, often the largest per-example gains.
  - (c) Perturbation or fine-tuning response features (G-Drift, FSD, MoPe). White-box.
- Combining (a) and (b) with features from the target model is the natural extension.
- Gains are largest where some base signal exists (ArXiv, Math, PubMed, GitHub), and near zero on web text (Pile-CC, HackerNews).

### Gaps
- LUMIA's per-benchmark tables (which Pile subsets, and the dedup-model numbers) were not retrieved.
- No source found reports TPR@1%FPR for LUMIA or G-Drift.
- Whether the "Supervised MIA via fine-tuning a classifier LLM" line of work applies to pretraining (as opposed to fine-tuning) was not located.

## Q4. What is reported about TPR at low FPR, and which signals help most there?

### Takeaway
Low-FPR results on dedup Pythia/MIMIR:
- Single-score attacks give about 1-20% TPR at 1% FPR on the moderate 7-gram/0.2 split, depending on domain, and about 1% (chance) on the hard 13-gram/0.8 split.
- CAMIA's loss-trajectory features with calibrated p-value fusion or a supervised LR give the biggest low-FPR gains:
  - ArXiv: 32-33% vs 15-20%
  - DM Math: 72% vs 55% (supervised)
  - Pythia-70M: 23% vs 7%
- Min-K%++ improves AUC but can be worse than LOSS at 1% FPR.

### Cited Findings
- CAMIA TPR@1%FPR on Pythia-deduped 2.8B and on Pythia-70M / GPT-Neo-125M: see Q1. The hard 13-gram/0.8 split gives about 1% TPR for most methods. — [arXiv html 2409.13745v2](https://arxiv.org/html/2409.13745v2)
- Min-K%++ reports TPR@5%FPR rather than 1%:
  - MIMIR average 8.4-12.6 across Pythia 160M-12B
  - WikiMIA average 22.6-25.2 — [arXiv html 2404.02936](https://arxiv.org/html/2404.02936)
- Blind baselines also win at low FPR on shifted datasets: Gutenberg 55.1 vs 18.8 and arXiv all-vs-1-month 10.6 vs 5.9 TPR@1%FPR. On same-distribution arXiv 1-month-vs-1-month, the best MIA gets only 2.5% TPR@1%FPR (blind 2.7%), which is essentially chance. — [arXiv html 2406.16201v2](https://arxiv.org/html/2406.16201v2)
- Hayes et al. stress per-sample instability: many individual decisions are coin flips across training seeds, even for LiRA. — [arXiv 2505.18773](https://arxiv.org/abs/2505.18773)

### Inferences
- Signals that help at the low-FPR tail include:
  - early-token (cut-off) loss and the slope of the loss curve
  - counts of very-low-loss tokens, which reflect partial verbatim memorization
  - loss drop under input repetition (in-context copy vs memorized)
  - reference or calibration normalization (Ref and FSD remove per-sample difficulty)
- These target a few highly memorized samples rather than shifting the mean, which is what TPR@1%FPR rewards.
- Set-level aggregation (dataset inference, Puerto et al. document/collection-level) is the recommended route when per-sample TPR at low FPR is inherently capped near chance.

### Gaps
- TPR@1%FPR on MIMIR 13-gram/0.8 was not found for supervised or white-box methods (LUMIA, G-Drift, FSD), nor for Infilling Score.
- Hayes et al.'s exact TPR@0.1%/1%FPR figures were not retrieved.
- No source located gives TPR@0.1%FPR for pretrained-LLM MIAs on MIMIR.
