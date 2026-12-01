# Perturbation-, neighbour-, prefix- and sampling-based MIAs for LLMs, and how they transfer to code

Scope: neighbourhood/perturbation attacks (Neighbour, PAC), prefix/context conditioning (ReCaLL, Con-ReCall), distribution calibration (DC-PDD), context/trajectory (CAMIA), sampling/label-only (SaMIA, PETAL), multiple-choice (DE-COP), plus code-specific work (code transformations, SynPrune, CodeMI, AdvPrompt-MIA, CGMIA, CodeSnitch, TraWiC). Venues marked "(venue from memory)" were not shown on the fetched page and should be double-checked before citing.

## Q1. How does each method work, and what results does it report?

### Takeaway
Of the conditioning methods, ReCaLL (and Con-ReCall, which needs member prefixes as well) is the only one with strong reported gains on held-out text, and it is also the best method in the one large code benchmark, CodeSnitch: average AUC 0.796 against 0.612 for PPL across 8 code LLMs. Neighbour, PAC, SaMIA and PETAL add only a few AUC points over LOSS/Min-K%, or none, and cost 5 to 100 times more. On MIMIR GitHub, plain zlib is within about 1 AUC point of all of them.

### Cited Findings

**Neighbourhood attack (Mattern et al. 2023)**
- Method: build neighbours by replacing one word using BERT-base with embedding dropout p=0.7 on the target token, so meaning is kept. 100 neighbours per sample in the main setting. The score is the target loss minus the mean neighbour loss. No reference model is needed. Cost: about n+1 = 101 target forward passes per sample, plus BERT calls per position. — [Mattern et al., arXiv:2305.18462](https://arxiv.org/html/2305.18462) (Findings of ACL 2023, venue from memory)
- Results on fine-tuned GPT-2 base (117M):
  - AUC: News 0.79, Twitter 0.77, Wiki 0.62. LOSS scores 0.64/0.60/0.52 and LiRA with a base reference 0.76/0.75/0.54. An oracle reference reaches 0.94/0.89/0.90.
  - TPR@1%FPR: 8.29 / 7.35 / 2.32%. LOSS: 3.50 / 2.08 / 1.06%. Oracle LiRA: 18.9 / 13.9 / 11.7%.
  - Source: [Mattern et al.](https://arxiv.org/html/2305.18462)
- Negative result on pretraining (MIMIR GitHub, Pythia-dedup), AUC by model size:

  | Model | Neighbour | zlib |
  |---|---|---|
  | 70M | .635 | .648 |
  | 160M | .638 | .656 |
  | 1.4B | .650 | .670 |
  | 2.8B | .698 | .717 |
  | 6.9B | .654 | .684 |
  | 12B | .660 | .690 |

  zlib wins at every size, and Neighbour beats LOSS only at 70M, 160M and 2.8B. In the setup used there, neighbours replace 5% of token spans using BERT. The paper concludes that most MIAs are near random (AUC < 0.6) on every domain except GitHub, and that much of the earlier apparent success came from temporal distribution shift. — [Duan et al., "Do Membership Inference Attacks Work on LLMs?", arXiv:2402.07841](https://arxiv.org/html/2402.07841) (COLM 2024, venue from memory)
- Cost on 1,000 Arxiv samples on one A100: Neighbour about 500 min, Reference about 50 min, Zlib/Min-K about 25 min, CAMIA about 38 min. — [Chang et al., CAMIA, arXiv:2409.13745](https://arxiv.org/html/2409.13745)

**PAC: Polarized Augment Calibration (Ye et al., Findings of ACL 2024)**
- Method: the polarized distance L_M(z) is the mean log-prob of the top 5% most probable tokens minus the mean log-prob of the bottom 30%. Augmentations randomly swap 2 tokens, repeated m = 0.3·|z| times. N = 5 augmented copies. Score = L_M(z) − mean L_M(augmented). Hyperparameters were grid-searched on a StackMIA validation set with LLaMA-13B. Black-box use recovers log-probs through OpenAI `logit_bias` plus binary search. Cost: about 6 forward passes per sample. — [Ye et al., arXiv:2405.11930](https://ar5iv.labs.arxiv.org/html/2405.11930); [ACL Anthology 2024.findings-acl.644](https://aclanthology.org/2024.findings-acl.644)
- Mean AUC: WikiMIA 0.657 (original) / 0.659 (synonym), StackMIAsub 0.621 / 0.577. Per model on WikiMIA: Pythia-6.9B 0.697, LLaMA-13B 0.706, LLaMA2-13B 0.560. The mean gain over Min-K% is +4.5 points on WikiMIA and +5.9 points on StackMIAsub. In the ablation, random swap beat neighbour generation, synonym replacement and deletion, and removing augmentation cost 4.2 to 5.4 AUC points. No TPR@low-FPR numbers were reported. — [Ye et al.](https://ar5iv.labs.arxiv.org/html/2405.11930) (code: github.com/yyy01/PAC)

**ReCaLL (Xie et al. 2024)**
- Method: ReCaLL(x) = LL(x|P) / LL(x), where P is a fixed concatenation of n known non-member texts. n (1 to 12, analysed up to 28) is the only hyperparameter. Members change less when conditioned on non-member context, so their ratio is higher. The paper says the cost is "two LL calculations per sample" plus the prefix tokens. — [Xie et al., arXiv:2406.15968](https://arxiv.org/html/2406.15968) (EMNLP 2024, venue from memory)
- WikiMIA AUC: average 90.1 / 91.3 / 90.0 for lengths 32 / 64 / 128, against 75.3 / 75.9 / 75.2 for Min-K%++. Pythia-6.9B: 91.6 / 93.0 / 92.6. WikiMIA TPR@1%FPR averages 17.5 / 15.4 / 16.9%, against Min-K% 7.5 / 7.3 / 4.0%. — [Xie et al.](https://arxiv.org/html/2406.15968)
- MIMIR GitHub, 13-gram (Pythia 160M / 1.4B / 2.8B / 6.9B / 12B):

  | Metric | Method | 160M | 1.4B | 2.8B | 6.9B | 12B |
  |---|---|---|---|---|---|---|
  | AUC | ReCaLL | 64.9 | 70.0 | 71.7 | 74.2 | 74.8 |
  | AUC | zlib | 67.4 | 70.8 | 72.1 | 73.8 | 74.7 |
  | TPR@1%FPR | ReCaLL | 11.6 | 21.5 | 23.1 | 22.5 | 24.6 |

  — [Xie et al.](https://arxiv.org/html/2406.15968)
- MIMIR GitHub, 7-gram: ReCaLL AUC is 83.5 to 91.6 and zlib is 87.9 to 91.7, so zlib wins at every size. TPR@1%FPR is 32.3 to 56.2% for ReCaLL and 56.2 to 62.1% for zlib. — [Xie et al.](https://arxiv.org/html/2406.15968)
- Caveats stated by the authors or visible in the tables:
  - Shot count was tuned on the test data, with no validation set.
  - A GitHub prefix used on WikiMIA drops AUC to 69.5 to 72.4, against 88.8 with an in-domain prefix.
  - Synthetic GPT-4o prefixes lose 8 to 10 AUC points on Pythia-6.9B.
  - Dynamic prefixes underperform a fixed prefix.
  - Source: [Xie et al.](https://arxiv.org/html/2406.15968)

**Con-ReCall (Wang et al. 2024)**
- Method: score = (LL(x|P_nonmem) − γ·LL(x|P_mem)) / LL(x). It needs both member and non-member prefixes, which means about 3 scoring passes. — [Wang et al., arXiv:2409.03363](https://arxiv.org/html/2409.03363)
- WikiMIA, Pythia-6.9B (AUC / TPR@5%FPR):

  | Length | Con-ReCall | ReCaLL |
  |---|---|---|
  | 32 | 96.0 / 77.1 | 87.0 / 42.9 |
  | 64 | 98.2 / 88.8 | 90.6 / 47.4 |
  | 128 | 96.6 / 84.6 | 90.7 / 55.8 |

  — [Wang et al.](https://arxiv.org/html/2409.03363)
- Negative result on MIMIR GitHub:
  - 7-gram 6.9B: 90.5 / 72.1 against ReCaLL's 90.1 / 71.7.
  - 7-gram 2.8B: TPR is lower than ReCaLL's (57.8 against 60.5).
  - 13-gram 6.9B: 74.5 / 42.3, against 74.5 / 42.4 for ReCaLL.
  - Performance is sensitive to γ, and how to choose prefixes is still open.
  - Source: [Wang et al.](https://arxiv.org/html/2409.03363)

**DC-PDD (Zhang et al. 2024)**
- Method: per-token score α_i = −p(x_i; M)·log p(x_i; D′), where D′ is a token frequency distribution from about 15GB of C4 with Laplace smoothing. Each α_i is clipped at a (0.01 recommended), and the score averages over first occurrences of each token only. Cost: 1 forward pass plus a one-time corpus count. — [Zhang et al., arXiv:2409.14781](https://arxiv.org/html/2409.14781) (EMNLP 2024, venue from memory)
- Results:
  - WikiMIA AUC: OPT-6.7B 0.677, Pythia-6.9B 0.698, LLaMA-13B 0.697, NeoX-20B 0.766.
  - BookMIA (GPT-3): 0.725. PatentMIA: 0.699 / 0.689.
  - TPR@5%FPR: 0.18 to 0.34.
  - Source: [Zhang et al.](https://arxiv.org/html/2409.14781)
- On code, SynPrune reports DC-PDD at 50.1 / 41.2 / 43.7 / 41.3 AUROC on Pythia-2.8B / GPT-Neo-2.7B / StableLM-3B / GPT-J-6B, which is roughly chance. — [Li et al., arXiv:2511.07033](https://arxiv.org/html/2511.07033)

**CAMIA (Chang et al. 2024)**
- Method: features from the per-token loss trajectory:
  - token-diversity-calibrated loss and cut-off loss over the first T′ tokens
  - slope of the loss, and counts of low-loss tokens
  - approximate entropy and Lempel-Ziv complexity of the loss sequence
  - loss drop when the input is repeated
  Each feature is turned into a p-value against non-member calibration data, and the p-values are combined with Edgington, Fisher or George. Cost: 1 pass, plus 1 for the repeat signal. — [Chang et al., arXiv:2409.13745](https://arxiv.org/html/2409.13745)
- MIMIR GitHub, Pythia-dedup 2.8B, TPR@1%FPR: CAMIA-Edgington 63.3%, against zlib 46.1%, Min-K% 40.6% and LOSS 39.8%.
- Across sizes (CAMIA-Edgington, AUC / TPR@1%FPR):

  | Model | CAMIA | zlib |
  |---|---|---|
  | 70M | 0.85 / 43.0 | 0.86 / 48.9 (zlib wins) |
  | 2.8B | 0.90 / 60.2 | 0.90 / 42.0 |
  | 12B | 0.91 / 61.4 | 0.91 / 36.7 |

  The LR+PCA variant reaches 0.92 / 63.8% at 12B.
- Negative results: near-random (about 1% TPR) on the hard 13_gram_0.8 split. Weak on Pile-CC and HackerNews. On Mathematics, a blind bag-of-words baseline beats it.
- Source: [Chang et al.](https://arxiv.org/html/2409.13745)

**SaMIA (Kaneko et al. 2024)**
- Method: take the first 50% of the text as the prompt and sample m = 10 continuations. Score is the mean ROUGE-1 recall between the samples and the real second half. SaMIA*zlib multiplies by zlib entropy. It needs no logits. — [Kaneko et al., arXiv:2404.11262](https://arxiv.org/html/2404.11262)
- WikiMIA macro AUC / TPR@10%FPR:

  | Model | SaMIA*zlib | Min-K% |
  |---|---|---|
  | GPT-J-6B | 0.66 / 26.0 | 0.69 / 26.8 |
  | OPT-6.7B | 0.71 / 37.3 | 0.64 / 25.8 |
  | Pythia-6.9B | 0.66 / 23.7 | 0.68 / 26.6 |
  | LLaMA-2-7B | 0.62 / 20.0 | 0.54 / 10.7 |

  — [Kaneko et al.](https://arxiv.org/html/2404.11262)
- Cost: about 48 V100 GPU-hours per model for WikiMIA, which has only about 1.6k samples.
  - Returns flatten after about 5 samples.
  - Precision-based ROUGE is at chance.
  - The method is weak on short (32-token) texts: 0.55 against 0.64 for LOSS on GPT-J.
  - Only WikiMIA was tested, and that benchmark has a temporal-shift confound.
  - Source: [Kaneko et al.](https://arxiv.org/html/2404.11262)

**PETAL (He et al. 2025): label-only**
- Method: a surrogate model (GPT-2-XL) fits a linear regression from token-level semantic similarity to log-prob. This approximates per-token probabilities of the target from greedy-generated tokens alone. Cost: about (n−1)(n+2)/2 input tokens for an n-token sample, reducible to (n−1)(n+2)/8. That is quadratic in length, so expensive for long files. — [He et al., arXiv:2502.18943](https://arxiv.org/html/2502.18943) (USENIX Security 2025, venue from memory)
- MIMIR GitHub (PETAL against logit PPL):

  | Model | AUC | TPR@1%FPR |
  |---|---|---|
  | Pythia-160M | 0.83 vs 0.84 | 26.4 vs 30.4% |
  | Pythia-1.4B | 0.85 vs 0.86 | 31.2 vs 35.6% |
  | Pythia-2.8B | 0.85 vs 0.87 | 33.6 vs 43.2% |
  | Pythia-6.9B | 0.87 vs 0.88 | 44.4 vs 48.8% |

  On WikiMIA Pythia-6.9B: 0.64 AUC and 4.9% TPR@1%FPR. Label-only perturbation baselines (word swap, random swap, back-translation) are at chance on WikiMIA (0.47 to 0.51). — [He et al.](https://arxiv.org/html/2502.18943)

**DE-COP (Duarte et al. 2024)**
- Method: a multiple-choice quiz in which the model must pick the verbatim passage among paraphrases, so recognising verbatim training text is the signal. With logits it beats the prior best by 9.6 AUC points. Fully black-box, it averages about 72% accuracy at detecting suspect books, where prior methods reach about 4%. Benchmark: BookTection, 165 books. — [Duarte et al., arXiv:2402.09910](https://arxiv.org/abs/2402.09910) (ICML 2024, venue from memory)

### Inferences
- The "perturb and compare" family (Neighbour, PAC, label-only robustness attacks) works when the target is fine-tuned on a small set (GPT-2 on News: 0.79 AUC). On pretraining-scale, deduplicated data it collapses to roughly LOSS or zlib level.
- Prefix conditioning (ReCaLL) is the one family with large reported gains. Those gains depend on in-domain non-member prefixes, and on WikiMIA and CodeSnitch they may partly exploit temporal distribution shift, since the prefixes and the non-members share the post-cutoff distribution.
- DE-COP and SaMIA-style tests need paraphrases or generations. For code, the analogues would be semantically equivalent rewrites (DE-COP) or completing the second half of a file (SaMIA). No paper evaluating either directly on code LLMs was found.

### Gaps
- No primary numbers were found for an infilling (FIM) based MIA on code LLMs. TraWiC (below) uses masked identifier prediction, which is close to FIM, but the snippets do not say whether it uses FIM prompting.
- Exact DE-COP AUC tables and query counts were not retrieved, because only the abstract page loaded.
- MIMIR TPR@1%FPR for the Neighbour attack (Duan et al., Table 11) was not retrieved.

## Q2. Code-specific perturbations: do members' likelihoods change more under semantics-preserving transforms?

### Takeaway
Yes, indirectly but consistently. Identifier renaming is the transform that most reduces member likelihood and MIA success, which suggests memorisation of exact identifier surface form. Formatting changes do little. No paper was found that turns this sensitivity into a strong, deduplicated pretraining-MIA signal. AdvPrompt-MIA does so only on fine-tuned models, and it fails on the pretraining benchmark CodeSnitch.

### Cited Findings
- **CodeSnitch (Li et al. 2025)**
  - Benchmark: 9,600 functions, with 1,600 members and 1,600 non-members for each of Python, Java and C++. Members come from The Stack and the DeepSeek-Coder corpus. Non-members are from repos with over 10k stars created after 2024-01-01. Functions are AST-filtered, deduplicated by signature, and the paper reports 0.0% cross-set contamination.
  - Models: SantaCoder-1.1B, StarCoder2-3B/7B, CodeLlama-7B/13B, DeepSeek-Coder 1.3B/6.7B/33B.
  - Source: ["Are AI Coders Snitches?", arXiv:2507.17389](https://arxiv.org/html/2507.17389)
- **CodeSnitch mutation results** — [arXiv:2507.17389](https://arxiv.org/html/2507.17389)
  - T1 formatting: only minor changes.
  - T2a identifier renaming: most methods degrade. For example, Min-30% on StarCoder2-7B falls from 0.604 to 0.539.
  - T2b random 8-character identifiers: further degradation, and several methods approach chance.
  - T3 statement rewrites: token-probability methods degrade, while Ref and Neighbour are more stable. ReCaLL stays best (0.730 on StarCoder2-7B).
  - Hybrid mutation: ReCaLL falls from 0.786 to 0.711.
  - "Reverse Code Mutation" normalisation recovers about 0.13 AUC.
- **SECT study (Yang, Velasco et al.)**
  - Setup: 23 semantically equivalent code transformation rules, including RenameVariable, For2While, Switch2If and Unary2Add. Models were fine-tuned on the GitHub Java Corpus: CodeGPT, CodeGen, deepseek-coder-1.3b, stable-code-3b, Mellum-4b, starcoder2-3b/7b and CodeLlama-7b. MI methods were LOSS, Min-K and zlib.
  - RenameVariable cuts LOSS-MI success by 10.19% on deepseek-coder-1.3b while task accuracy drops only 0.63%.
  - Renaming reduces MI in 6 of 8 models.
  - The authors recommend that MI methods de-emphasise variable names.
  - The review page leaves unclear whether these figures are percentage points or relative changes.
  - Sources: [DOI 10.1145/3744916.3787843](https://doi.org/10.1145/3744916.3787843) (ACM, likely ICSE 2026 by the DOI prefix; unverified); [arXiv:2512.15468](https://arxiv.org/html/2512.15468v1); summary via [Moonlight review](https://www.themoonlight.io/en/review/how-do-semantically-equivalent-code-transformations-impact-membership-inference-on-llms-for-code)
- **AdvPrompt-MIA (Jiang et al. 2025)**
  - Method: 11 semantics-preserving variants per sample, across 5 types: dead branches (2), redundant declarations (2), variable/method renaming (2), debug prints (2) and dead loops (3). That is 12 queries per sample.
  - Features: 27 in total. They are the CodeBERT similarities between the output and the ground truth, plus the normalised perplexity changes, each with its mean and standard deviation. They feed an MLP trained on about 20% known members.
  - Results on LoRA-fine-tuned 7B models: CodeLlama-7B AUC 0.97 on HumanEval (TPR 0.85 at FPR 0.05) and 0.95 on APPS. StarCoder2-7B: 0.92 / 0.91.
  - Evidence that members are less sensitive to perturbation is only qualitative (Fig. 1). Removing the standard deviation of similarity hurts most in the ablation.
  - Source: [Jiang et al., arXiv:2511.15107](https://arxiv.org/html/2511.15107)
- **AdvPrompt-MIA fails on pretraining data:** in CodeSnitch it averages AUC 0.565 and TPR@5%FPR 0.090, which is below PPL at 0.612. — [arXiv:2507.17389](https://arxiv.org/html/2507.17389)
- **SynPrune (Li et al. 2025)**
  - Method: remove tokens forced by 47 Python syntax conventions (closing brackets, `:` after `if`/`def`, and so on) before averaging NLL.
  - Benchmark: 1,000 Pile functions against 1,000 functions from post-2024 repos.
  - AUROC at 1:1:

    | Model | SynPrune | Loss | zlib | Min-K% | DC-PDD |
    |---|---|---|---|---|---|
    | Pythia-2.8B | 61.3 | 38.4 | 33.2 | 38.8 | 50.1 |
    | GPT-Neo-2.7B | 59.7 | 43.7 | 35.5 | 41.8 | 41.2 |
    | StableLM-3B | 61.3 | 33.3 | 32.0 | 34.2 | 43.7 |
    | GPT-J-6B | 59.7 | 43.3 | 35.7 | 41.1 | 41.3 |

  - Baselines below 0.5 point to a length or distribution confound: members average 14 lines of code, non-members 25.
  - Source: [Li et al., arXiv:2511.07033](https://arxiv.org/html/2511.07033)
- **CodeMI (Wan et al.)**
  - Method: shadow models, rank-histogram features of the output, and an MLP classifier.
  - Results: LSTM 0.842 accuracy / 0.902 AUC, CodeGPT 0.804 AUC, CodeGen-2B 0.656 AUC, StarCoder-15.5B 0.590 AUC.
  - The authors say membership in large code LLMs is hard to detect.
  - Source: [Wan et al., arXiv:2404.14296](https://arxiv.org/html/2404.14296)
- **TraWiC (Majdinasab, Nikanjam, Khomh)**
  - Method: mask program-unique syntactic and semantic identifiers (variable and function names, strings, comments), ask the model to predict them, and train a classifier on match features.
  - Results: detects 83.87% of training code, against 47.64% for the NiCad clone detector. Needs 13 LLM calls against 82 for earlier approaches in their example.
  - Source: [arXiv:2402.09299](https://arxiv.org/abs/2402.09299)
- **CGMIA (Zhao et al., TOSEM per page)**
  - Method: no input perturbation. 5 sampled outputs per prompt, CodeBLEU/edit-distance/perplexity/pass-rate features plus CodeBERT embeddings, a CNN+MLP, and a LoRA shadow model.
  - Results on benchmark contamination: AUC 0.95 on Qwen2.5-Coder-3B, 0.94 on CodeGemma-2B, 0.95 on DeepSeek-Coder-1.3B and 0.89 on Phi-2.
  - The paper reports no TPR@low FPR and does not compare against Min-K/ReCaLL.
  - Source: [arXiv:2609.09865](https://arxiv.org/html/2609.09865v1)

### Inferences
- The asymmetry that renaming hurts and formatting barely matters points to identifier choices as the main memorised surface form. A "rename-delta" feature (NLL(renamed) − NLL(original), with consistent alpha-renaming of locals) should be larger for members than for non-members. That is the code analogue of Neighbour/PAC. However, the only direct test of a perturbation-delta classifier on pretraining code (AdvPrompt-MIA on CodeSnitch) failed. So the delta is probably a weak, complementary feature, not a standalone attack.
- Formatting and comment changes probably add mostly noise, because tokenizer-level whitespace shifts change NLL for members and non-members alike.
- Strong results from AdvPrompt-MIA and CGMIA come from fine-tuning for 5 epochs on small sets, plus supervised classifiers. They do not transfer to single-pass pretraining.

### Gaps
- I found no paper that reports the per-sample distribution of ΔNLL under renaming separately for members and non-members on a pretrained (not fine-tuned) StarCoder-family model, with TPR@1%FPR.
- No numbers were found on dead-code insertion as a stand-alone MIA signal for pretrained models. In AdvPrompt-MIA it is bundled into the 11 variants.

## Q3. Which give the best TPR@1%FPR in same-distribution, deduplicated settings, and which fail?

### Takeaway
On deduplicated Pythia with MIMIR GitHub (the closest public analogue to "same-distribution code"), CAMIA has the best reported TPR@1%FPR: about 60 to 63% at 2.8B to 12B, against about 40 to 46% for LOSS/zlib. ReCaLL and PETAL do not beat zlib there, and Neighbour does not beat zlib on AUC. On the hard 13-gram split, everything except ReCaLL is close to random. ReCaLL reaches about 11 to 25% TPR@1%FPR on GitHub, but zlib is equal on AUC there.

### Cited Findings
- CAMIA, GitHub, Pythia-dedup 2.8B: 63.3% TPR@1%FPR against 46.1% for zlib. On the 13_gram_0.8 split, CAMIA and most methods are about 1% TPR. — [Chang et al.](https://arxiv.org/html/2409.13745)
- ReCaLL, MIMIR GitHub 13-gram: AUC within ±2.5 of zlib, TPR@1%FPR 11.6 to 24.6%. On 7-gram, zlib beats ReCaLL on both AUC and TPR at every size. — [Xie et al.](https://arxiv.org/html/2406.15968)
- Neighbour, MIMIR GitHub deduplicated: AUC 0.635 to 0.698, below zlib at every size. Duan et al. conclude that MIAs are near random outside GitHub and that apparent wins come from distribution shift. — [Duan et al.](https://arxiv.org/html/2402.07841)
- PETAL is below PPL on GitHub TPR@1%FPR at every size (for example 33.6 against 43.2% at 2.8B). — [He et al.](https://arxiv.org/html/2502.18943)
- Con-ReCall adds no gain over ReCaLL on GitHub 13-gram. — [Wang et al.](https://arxiv.org/html/2409.03363)
- CodeSnitch: ReCaLL is best on all 8 code models (average AUC 0.796, TPR@5%FPR 0.281), but its non-member prefixes share the post-2024 distribution of the non-members. Neighbour scores 0.574 / 0.090 and CodeMI 0.511 / 0.000. — [arXiv:2507.17389](https://arxiv.org/html/2507.17389)
- Failures on code: DC-PDD is at or below chance on SynPrune's benchmark. CodeMI is near random on StarCoder-15.5B (0.59 AUC) and in CodeSnitch. AdvPrompt-MIA is weak on CodeSnitch. — [SynPrune](https://arxiv.org/html/2511.07033); [CodeMI](https://arxiv.org/html/2404.14296); [CodeSnitch](https://arxiv.org/html/2507.17389)

### Inferences
- When members and non-members come from the same distribution with no time split, as in a competition with hidden labels from one pool, the expected ranking is:
  1. CAMIA-style loss-trajectory features and zlib/LOSS calibration
  2. ReCaLL, if member and non-member prefixes from the same pool are available. With a labelled pool, Con-ReCall becomes feasible, because both member and non-member prefixes are known.
  3. Neighbour, PAC, SaMIA and PETAL last, because each one's best numbers come from temporally shifted benchmarks such as WikiMIA.
- Because ReCaLL's shot count was tuned on test data and its prefixes shared the non-member distribution, its gain under true IID splits is probably much smaller than the WikiMIA or CodeSnitch numbers suggest.

### Gaps
- No paper reports TPR@1%FPR for ReCaLL, PAC or SaMIA on an IID, deduplicated code split with a StarCoder-family target.

## Q4. Practical cost on a ~3B model for ~5k files (and ~49k labelled files)

### Takeaway
In forward passes per sample:

| Method | Forward passes per sample |
|---|---|
| LOSS, zlib, Min-K, DC-PDD, CAMIA | 1 (CAMIA's repeat signal makes it 2) |
| ReCaLL | about 2, less if the fixed prefix's KV cache is reused |
| Con-ReCall | about 3 |
| PAC | 6 |
| AdvPrompt-MIA | 12 |
| Neighbour | about 100 (plus a BERT generator) |

SaMIA needs about 10 sampled continuations (5 is enough). PETAL's token count grows quadratically with length. On 5k files, everything up to PAC or rename-delta is cheap. Neighbour, SaMIA and PETAL become hard on 49k files in a 24h budget.

### Cited Findings
- Measured times on 1,000 Arxiv samples on one A100: Neighbour about 500 min, Reference about 50 min, Min-K/zlib about 25 min, CAMIA about 38 min. — [Chang et al.](https://arxiv.org/html/2409.13745)
- SaMIA: about 48 V100 GPU-hours per model for WikiMIA, which has about 1.6k short samples. Saturates at about 5 samples. — [Kaneko et al.](https://arxiv.org/html/2404.11262)
- ReCaLL: "two LL calculations per sample". The prefix length counts against the context window, and performance plateaus once the prefix exceeds it. — [Xie et al.](https://arxiv.org/html/2406.15968)
- PAC: N=5 augmentations. — [Ye et al.](https://ar5iv.labs.arxiv.org/html/2405.11930)
- PETAL: about (n−1)(n+2)/2 input tokens per n-token sample. — [He et al.](https://arxiv.org/html/2502.18943)
- AdvPrompt-MIA: 12 queries per sample. TraWiC: about 13 calls per file in the example. — [Jiang et al.](https://arxiv.org/html/2511.15107); [TraWiC](https://arxiv.org/abs/2402.09299)

### Inferences
These are back-of-envelope figures, not from sources.
- **Throughput assumption:** a 3B model costs about 6 GFLOP per token. At a realistic 30 to 40% MFU in bf16, one A100 processes about 15 to 25k tokens/s. On a T4 (fp16, about 65 TFLOPS peak), expect roughly 5 to 10 times slower.
- **Per-pass cost:** 5k files at about 1.5k tokens each is about 7.5M tokens, or roughly 5 to 10 min per pass on an A100. 49k files is about 75M tokens, or roughly 1 to 1.5 h per pass.
- **Cost per method:**

  | Method | 5k files (A100) | 49k files |
  |---|---|---|
  | ReCaLL (cached fixed prefix) | about 10 to 20 min | about 2 to 3 h |
  | PAC (6 passes), A100 | about 1 h | about 6 to 9 h |
  | Rename-delta with 2 to 4 variants | about 15 to 40 min | about 3 to 6 h |
  | Neighbour (100 passes), A100 | about 8 to 16 h | not feasible in 24h |
  | SaMIA (5 to 10 continuations of about 750 tokens) | many hours | not feasible in 24h |
  | PETAL (quadratic in length) | impractical for 1k-token or longer files | impractical |

  SaMIA's cost comes from autoregressive decoding, which is memory-bound and about 10 to 50 times slower per token than scoring. Even well batched, it is many hours for 5k files.
- **Reusing the fixed prefix:** for ReCaLL, the fixed prefix's KV cache can be computed once and broadcast across the batch, so the extra cost is close to one pass.
- **Recommendation:** use cheap single-pass features (CAMIA trajectory, zlib, Min-K%++, SynPrune-style syntax-pruned NLL), plus ReCaLL/Con-ReCall with prefixes drawn from the labelled pool, plus at most a small number of rename-delta passes. Skip Neighbour, SaMIA and PETAL.

### Gaps
- No source reports measured wall-clock for any of these methods on a 3B code model or on a T4. The figures above are extrapolations.
