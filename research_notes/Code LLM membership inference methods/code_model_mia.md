# Code LLM membership inference methods

## Q1. Which papers study MIA / contamination / provenance on code models, what do they do, and what numbers do they report (esp. StarCoder family)?

### Takeaway
On realistic large pretrained code LLMs (StarCoder/StarCoder2/Mellum), plain likelihood MIAs (Loss, Min-K%) sit at about 0.59-0.64 AUC. The best published file-level result on the Poisoned Chalice data is SERSEM, at about 0.79 AUC on StarCoder2-3B/7B and 0.753 on held-out Mellum-4B. It gets there by training supervised probes on internal activations plus syntax-aware token weighting. Very high numbers (AUC 0.9 or more, TPR 0.95 at FPR 0.10) come from fine-tuned or overfit settings, from benchmark-leak settings, or from shadow models trained on known members. They do not transfer to the pretrained-file setting.

### Cited Findings
**Gotcha (Yang et al., IEEE TSE 2024; arXiv 2310.01166)**
- Authors: Zhou Yang, Zhipeng Zhao, Chenyu Wang, Jieke Shi, Dongsun Kim, Donggyun Han, David Lo. Gotcha is an MIA built for code completion models that combines the model input, the model output and the ground truth. Prior attacks were "close to random guessing", while Gotcha reaches TPR 0.95 at FPR 0.10. The paper also finds that more attacker knowledge (architecture, pre-training data) raises risk, and that changing the decoding strategy mitigates leakage — [arXiv abs](https://arxiv.org/abs/2310.01166)
- The generalizability study used CodeGen, CodeParrot, gpt-neo and PolyCoder variants (5 open-source models) — [search summary of arXiv 2310.01166](https://arxiv.org/html/2310.01166v2)
- When later papers rerun Gotcha as a baseline it scores much lower: AUC 0.58 on HumanEval and 0.56 on APPS against Code Llama 7B — [AdvPrompt-MIA, arXiv 2511.15107](https://arxiv.org/html/2511.15107). In CGMIA it averages AUC 0.84, 0.81, 0.83 and 0.64 on Qwen2.5-Coder, CodeGemma, DeepSeek-Coder and Phi-2 when used for benchmark-leak detection with a fine-tuned shadow model — [CGMIA, arXiv 2609.09865](https://arxiv.org/html/2609.09865v1)

**CodeMI: "Does Your Neural Code Completion Model Use My Code? A Membership Inference Approach" (Wan et al., arXiv 2404.14296, v2 Sep 2024)**
- Authors: Yao Wan, Guanghua Wan, Shijie Zhang, Hongyu Zhang, Pan Zhou, Hai Jin, Lichao Sun. The attack is black-box. Shadow models (LSTM or CodeGPT-style Transformer) mimic the target. Each output distribution is converted to the rank of the ground-truth token, the ranks are histogrammed, and an MLP classifies member vs non-member — [arXiv 2404.14296](https://arxiv.org/html/2404.14296)
- Accuracy / AUC by target:
  - LSTM target: 0.842 / 0.902 (LSTM shadow).
  - CodeGPT-small-py: 0.730 / 0.804.
  - CodeGen-2B-mono: 0.535 / 0.656.
  - StarCoder 15.5B (members from The Stack): 0.582 / 0.590 with an LSTM shadow and 0.548 / 0.584 with a Transformer shadow.
  - The perplexity baseline on LSTM reaches 0.728 accuracy and 0.776 AUC.

  The conclusion is that CodeGen and StarCoder are "difficult" to attack — [arXiv 2404.14296](https://arxiv.org/html/2404.14296)
- Other findings: 2 to 10 shadow models did not consistently help. Frequency-based query selection reached 0.814 accuracy with 20 queries — [arXiv 2404.14296](https://arxiv.org/html/2404.14296)

**TraWiC: "Trained Without My Consent: Detecting Code Inclusion in Language Models Trained on Code" (Majdinasab, Nikanjam, Khomh, Polytechnique Montreal; arXiv 2402.09299)**
- TraWiC is a model-agnostic, interpretable inclusion detector. It masks syntactic and semantic identifiers and elements of a script, then checks whether the model reproduces them. It reports up to 99.19% recall and 83.87% accuracy for detecting whether a project was in the training set. The clone detectors NiCad (47.64%) and JPlag (55%) do worse. Evaluation used 10,700+ files from 314 projects (v1: 9,400+ files, 263 projects) on SantaCoder, Llama-2 and Mistral — [arXiv 2402.09299 v4](https://arxiv.org/html/2402.09299v4); [PDF](https://arxiv.org/pdf/2402.09299). The numbers come from search-result excerpts of the paper and the full text was not read.

**Unveiling Memorization in Code Models (Yang et al., ICSE 2024; arXiv 2308.09932; DOI 10.1145/3597503.3639074)**
- Studied CodeParrot models, with a case study on Incoder and StarCoder. Of the top-100 outputs, 81% (Incoder) and 75% (StarCoder) contain snippets found on GitHub. 20,000 outputs of 512 tokens yielded more than 40,125 memorized snippets. The key factors are model size, output length and duplication in the training data — [arXiv 2308.09932](https://arxiv.org/pdf/2308.09932); [ICSE 2024 page](https://conf.researchr.org/details/icse-2024/icse-2024-research-track/69/Unveiling-Memorization-in-Code-Models)

**AdvPrompt-MIA: "Effective Code Membership Inference for Code Completion Models via Adversarial Prompts" (Jiang, Li, Huang, Su, Wang [HIT], Treude [SMU]; arXiv 2511.15107, Nov 2025)**
- The attack applies semantics-preserving perturbations: dead control branches, redundant variable declarations, variable/method renaming, debug prints and dead loops, giving 11 variants per input. Features are CodeBERT cosine similarity of completions plus normalized perplexity, 27 dimensions in total, fed to an MLP. The adversary knows about 20% of the training data. The most important feature is σ(similarity), and removing dead loops hurts most — [arXiv 2511.15107](https://arxiv.org/html/2511.15107)
- Results on Code Llama 7B:
  - HumanEval: TPR 0.85, FPR 0.05, AUC 0.97.
  - APPS: TPR 0.90, FPR 0.14, AUC 0.95.

  Baselines in the same setting: Gotcha 0.58/0.56, GT-Match 0.56/0.51, PPL-Rank 0.48/0.58, BUZZER-b 0.50/0.50 — [arXiv 2511.15107](https://arxiv.org/html/2511.15107)
- StarCoder2-7B: AUC 0.92 (HumanEval) and 0.91 (APPS). DeepSeek-Coder-7B: 0.91 and 0.89. Cross-dataset transfer for Code Llama: APPS to HumanEval 0.94, HumanEval to APPS 0.78. With only 5% known data, APPS AUC is 0.79. The setting uses fine-tuned or benchmark membership, not pretraining files — [arXiv 2511.15107](https://arxiv.org/html/2511.15107)

**CGMIA: "Keep Evaluation Fair: Detecting Data Leakage in Code Generation Benchmarks via Membership Inference Attacks" (Zhao, Chen, Lin, Xiang, Keung, Yu; arXiv 2609.09865, Sep 2026; listed as TOSEM)**
- The shadow model is LoRA fine-tuned on half of a benchmark. Five sampled generations per prompt give expert features (CodeBLEU, edit distance, perplexity, test pass rate), plus CodeBERT embeddings, fused by a 1D-CNN and an MLP. Average AUC over 8 benchmarks:
  - Qwen2.5-Coder-3B: 0.95
  - CodeGemma-2B: 0.94
  - DeepSeek-Coder-1.3B: 0.95
  - Phi-2: 0.89

  The best non-CGMIA baselines score 0.85, 0.85, 0.86 and 0.76. On StarCoder-7B it flags more than 65% of 108 known leaked APPS samples. With shadow/target architecture mismatch the AUC is 0.81-0.87 — [arXiv 2609.09865](https://arxiv.org/html/2609.09865v1)

**Semantically equivalent transformations vs MI (Yang, Velasco, Le-Cong, Haque, Xu, Poshyvanyk; ICSE 2026; arXiv 2512.15468; DOI 10.1145/3744916.3787843)**
- Each transformation rule costs at most 1.5% task accuracy. RenameVariable cuts MI success by 10.19% and has the strongest causal effect. Combining transformations does not reduce MI further. Code is at github.com/ncsu-softmax/mia_codetrans_causal — [arXiv abs 2512.15468](https://arxiv.org/abs/2512.15468)

**AST-PAC (Koohestani, Al-Kaswan, Katzy, Izadi, TU Delft; arXiv 2602.13240, Jan 2026)**
- ROC-AUC / PR-AUC on the Java subset of The Heap, all vs non-members:

  | Model | Loss | PAC |
  |---|---|---|
  | Mellum-4B | 0.628 / 0.764 | 0.696 / 0.827 |
  | StarCoder2-3B | 0.625 / 0.750 | 0.662 / 0.798 |
  | StarCoder2-7B | 0.635 / 0.758 | 0.675 / 0.806 |
  | SmolLM3-3B (general-purpose control) | 0.573 / 0.701 | 0.578 / 0.735 |

  — [arXiv 2602.13240](https://arxiv.org/html/2602.13240)
- Findings: near-duplicates are detected almost as well as exact members. Attacks peak on small-to-medium files and degrade on very large ones; on large files StarCoder2 scores PAC 0.630 vs Loss 0.522. Files with a high alphanumeric ratio and fewer AST nodes are easier. AST-PAC (tree-sitter-guided perturbations) helps on large, complex files but under-mutates small files. AST-PAC numbers appear only in a figure — [arXiv 2602.13240](https://arxiv.org/html/2602.13240)

**SERSEM (Dikici, Kara, Çağlar, Tüzün, Sav, Bilkent; arXiv 2604.01147; FSE Companion '26, DOI 10.1145/3803437.3807734)**: see Q3 for details. Overall AUC is 0.7913 on StarCoder2-3B and 0.7867 on StarCoder2-7B — [arXiv 2604.01147](https://arxiv.org/html/2604.01147)

**TU Delft bachelor theses (CSE3000, Jan 2026)**
- R. Koohestani, "The Poisoned Chalice: An Exploratory Study Into Polarized Augment Calibration for Membership Inference in Code LLMs". It runs PAC vs Loss on StarCoder2-3B and Mellum-4B over 100k Java files, and PAC separates better — [TU Delft repository](https://repository.tudelft.nl/record/uuid:a516cb1e-3450-4b24-b66a-271ba3331125). This is from a search snippet and the PDF was not read.
- Í. Jónsson, "Evaluating SURP MIA performance on code samples" compares SURP with Min-K% on code — [TU Delft repository](https://repository.tudelft.nl/record/uuid:90d6d77d-2e39-44d1-9042-b5d3fde38967). The numbers were not retrieved.

**"Am I in The Stack" (BigCode HF Space)**
- This is a lookup tool, not an MIA. It checks whether a GitHub username's repos are in The Stack v1.0, v1.1, v1.2 or v2.0. The Space code says StarCoder1 was trained on repos in v1.2 and StarCoder2 on v2.0.1. It works at repo/user granularity, not per file — [HF Space app.py](https://huggingface.co/spaces/bigcode/in-the-stack/raw/main/app.py); [BigCode The Stack docs](https://www.bigcode-project.org/docs/about/the-stack/)

### Inferences
- The setting decides the result. Fine-tuned models, small benchmarks and shadow models trained on known members give AUC 0.9 or more. Pretraining-scale file membership on StarCoder2/Mellum gives 0.56-0.70 with reference-free scores and about 0.79 with supervised activation probes. That second regime is what Poisoned Chalice tests.
- PAC beats Loss on the Heap Java subset (AST-PAC paper) but underperforms Loss on the debiased Poisoned Chalice data (0.563 vs 0.594 in the report; 0.47 in SERSEM's float16 run). This suggests perturbation methods are sensitive to dataset construction, and possibly to precision.

### Gaps
- I found no paper titled "Investigating the membership of code in StarCoder" and no code-specific DE-COP variant. Neither was verified to exist.
- I did not read the TraWiC full text. Its per-model breakdown (SantaCoder vs Llama-2 vs Mistral) is not recorded here.
- Gotcha's per-model AUCs (CodeGen, CodeParrot, etc.) were not retrieved, only the headline TPR/FPR.
- Almost no code-MIA paper reports TPR@1%FPR on StarCoder-family pretraining data.

## Q2. What is The Heap and how are members/non-members constructed? Any MIA baselines on it?

### Takeaway
The Heap (Katzy, Popescu, van Deursen, Izadi; TU Delft; FORGE 2025 Dataset Track) is a corpus of copyleft-licensed GitHub code in 57 languages. Each file carries Boolean exact-duplicate and near-duplicate flags against The Stack v1/v2, RedPajama, GitHub Code and CodeParrot. Files with no flags serve as non-members for StarCoder2-class models. The Heap paper reports no MIA experiments. MIA numbers on it come from AST-PAC and the Poisoned Chalice report.

### Cited Findings
- arXiv 2501.09653 (v1 Jan 16, 2025; v2 Dec 29, 2025) covers 57 languages, 733,663 repos, 96,990,250 raw files and 32,666,778 unique files. Repos were created between Jan 2008 and Aug 2024, with up to 50k repos per language sorted by stars — [arXiv 2501.09653v2](https://arxiv.org/html/2501.09653v2)
- Only copyleft licenses are included:
  - weak: CECILL, EPL, LGPL, MS-RL, MPL-2.0
  - strong: GPL-2.0/3.0
  - network: AGPL-3.0, EUPL, OSL-3.0

  This is meant to deter training use. The paper says the dataset is intended for research evaluation only — [arXiv 2501.09653v2](https://arxiv.org/html/2501.09653v2)
- Deduplication:
  - Comments are stripped with regexes and whitespace is removed before deduplication. The released files themselves are unaltered.
  - Exact duplicates are found by SHA-256.
  - Near duplicates use MinHash LSH (datasketch, 128 permutations, Jaccard > 0.7, 7-character shingles).
  - Files are flagged with one column per dataset rather than removed. The datasets are The Stack v2, The Stack, RedPajama, GitHub Code and CodeParrot (Python).
  - The Pile and CodeClippy are excluded.

  — [arXiv 2501.09653v2](https://arxiv.org/html/2501.09653v2)
- It was accepted to the FORGE 2025 Dataset Track — [search result for arXiv 2501.09653](https://arxiv.org/abs/2501.09653v1). The HF dataset is at [AISE-TUDelft/the-heap](https://huggingface.co/datasets/AISE-TUDelft/the-heap).
- The paper itself has no MIA or contamination experiments. It only says testing for inclusion "should" become possible, citing Maini et al. 2024 — [arXiv 2501.09653v2](https://arxiv.org/html/2501.09653v2)
- In Poisoned Chalice, members come from The Stack Edu, a subset of The Stack v2. Non-members come from The Heap, using the near-duplicate column. A bag-of-words classifier was trained and only the files it misclassified were kept. Languages are Go, Java, Python, Ruby and Rust — [Poisoned Chalice report, arXiv 2607.07481](https://arxiv.org/html/2607.07481v1)
- MIA baselines on Heap-based data: AST-PAC (Java Heap) gives Loss 0.625 and PAC 0.662 on StarCoder2-3B — [arXiv 2602.13240](https://arxiv.org/html/2602.13240). The competition data gives MinK 0.597, Loss 0.594 and PAC 0.563 on StarCoder2-3B — [arXiv 2607.07481](https://arxiv.org/html/2607.07481v1)

### Inferences
- The debiasing step (keeping only bag-of-words-misclassified files, plus the temporal filtering mentioned on the site) probably explains why baselines on competition data (about 0.59) sit below the AST-PAC Heap-Java numbers (about 0.63).
- The paper's abstract says "5757 programming languages" while its Table I lists 57. The abstract figure looks like a rendering typo.

### Gaps
- I did not fetch the HF dataset card, so the exact column names (e.g. `near_dups_stackv2`) are unverified here.

## Q3. The Poisoned Chalice competition: rules, metric, previous winners, participant reports, results

### Takeaway
The 1st edition ran at FSE 2026 (AIWare Competition Track). Its target was StarCoder2-3B/7B, with Mellum-4B held out, and it was scored by AUC-ROC. SERSEM won with 0.773 on StarCoder2-3B and 0.753 on Mellum-4B. CalibratedProbs was second, near the baselines. The 2nd edition is at ICSE 2027 (Kaggle "poisoned-chalice-icse27"). Final ranking there is decided only by Stage 2, which re-runs the notebook on an undisclosed code LLM and scores S = ½(AUC + novelty@1%FPR).

### Cited Findings
**Edition 1 (FSE 2026)**
- The report "The Poisoned Chalice of LLM Evaluation Report" is by Katzy, Al-Kaswan, Popescu (TU Delft) and Zhou Yang (U. Alberta). It appeared in FSE Companion '26 (Montreal, July 5-9, 2026), DOI 10.1145/3803437.3807733, arXiv 2607.07481 — [arXiv 2607.07481](https://arxiv.org/html/2607.07481v1)
- Setup:
  - Targets were StarCoder2-3B and 7B. Mellum-4B was held out to test generalization, and SmolLM2 was considered but left out of scope.
  - The metric is AUC-ROC. The report explicitly rejects TPR@xFPR because there is no agreed FPR.
  - Organizers ran submissions on their own hardware.
  - Baseline code is at github.com/AISE-TUDelft/PoisonedChalice.

  — [arXiv 2607.07481](https://arxiv.org/html/2607.07481v1)
- The report describes only two submitted systems — [arXiv 2607.07481](https://arxiv.org/html/2607.07481v1)
- Official results:

  | Rank | Method | Authors | StarCoder2-3B AUC | Mellum-4B (held-out) AUC |
  |---|---|---|---|---|
  | 1 | SERSEM | Dikici, Kara, Çağlar, Tüzün, Sav | 0.773 | 0.753 |
  | 2 | CalibratedProbs | Berndt, Bekmyradov, Bach, Baltes | 0.591 | 0.607 |
  | baseline | MinK%Prob | – | 0.597 | 0.613 |
  | baseline | Loss | – | 0.594 | 0.611 |
  | baseline | PAC (1,000 samples) | – | 0.563 | 0.568 |

  — [poisoned-chalice.org/results-2026](https://poisoned-chalice.org/results-2026)
- Conflict on CalibratedProbs: the report text says it reached 0.66 on the held-out set and claims an improvement of "about 66 percentage points", which is evidently a typo. It also attributes the 0.591 CAL_PROBS row to berndt2026evaluating. The results page lists 0.591 on StarCoder2-3B — [arXiv 2607.07481](https://arxiv.org/html/2607.07481v1) vs [results-2026](https://poisoned-chalice.org/results-2026)
- CalibratedProbs is average token log-probability adjusted by token diversity. Truncating to the first 200-300 tokens hurt. Its paper is "not yet public" — [arXiv 2607.07481](https://arxiv.org/html/2607.07481v1); [results-2026](https://poisoned-chalice.org/results-2026)
- Lessons the organizers drew:
  - Simple likelihood signals are insufficient.
  - There is a generalization gap: CalibratedProbs fell back to baseline level in the final evaluation.
  - Attacks are computationally expensive, and SERSEM could probe fewer layers.
  - Removing only confident members requires a very low FPR.

  — [arXiv 2607.07481](https://arxiv.org/html/2607.07481v1)

**SERSEM details (winner)**
- Weight mask: a character-level mask built from tree-sitter AST, regex, flake8 (Python only) and PyEnchant spellcheck. Weights:
  - boilerplate/syntax 0.1
  - standard identifiers 1.0
  - long identifiers (10 or more characters) 3.0
  - string literals 5.0
  - linter errors 5.0
  - comments / "multilingual slippage" 10.0
  - TODO-type tags 10.0
- Token score: the Z-score of the correct token's logit against the full vocabulary, passed through a sigmoid and weighted by the mask.
- Activation probes: forward hooks on every layer; mean pooling plus entropy-weighted pooling, concatenated. A per-layer MLP probe is trained with BCE (following LUMIA), and the top-5 layer probes are ensembled.
- Data: 5,000 samples per language for probe training and 5,000 per language for held-out evaluation.

— [arXiv 2604.01147](https://arxiv.org/html/2604.01147)

- SERSEM per-language AUC on StarCoder2-3B, with 7B in parentheses, against 3B baselines:

  | Language | SERSEM 3B (7B) | Loss 3B | MKP 3B | PAC 3B |
  |---|---|---|---|---|
  | Go | 0.8121 (0.8071) | 0.5978 | 0.6016 | 0.5023 |
  | Java | 0.7738 (0.7632) | 0.5856 | 0.5906 | 0.4637 |
  | Python | 0.8066 (0.8045) | 0.6027 | 0.6071 | 0.4700 |
  | Ruby | 0.8155 (0.8151) | 0.6302 | 0.6367 | 0.4237 |
  | Rust | 0.7402 (0.7379) | 0.5643 | 0.5658 | 0.4898 |

  Overall: SERSEM 0.7913 (0.7867); Loss 0.5881, MinK 0.5931, PAC 0.4712 — [arXiv 2604.01147](https://arxiv.org/html/2604.01147)
- Artifacts: code at github.com/Serdark4ra/SERSEM-Poisoned-Chalice-Competition-2026, weights at HF Serdark4r/SERSEM-Poisoned-Chalice-Competition-2026, and figshare 10.6084/m9.figshare.31911933 — [arXiv 2604.01147](https://arxiv.org/html/2604.01147); [poisoned-chalice.org](https://poisoned-chalice.org/)
- The paper's sample-count statement ("25,000 samples") is inconsistent with its stated splits — [arXiv 2604.01147](https://arxiv.org/html/2604.01147)

**Edition 2 (ICSE 2027, Dublin; Kaggle poisoned-chalice-icse27)**
- Organized by the AISE Lab at TU Delft (contacts: Al-Kaswan, Katzy, Popescu). No conference registration is needed. The 1st edition site is poisonedchalice.github.io. Starter kit: github.com/Poisoned-Chalice/starterkit-ICSE2027. Papers go through icse2027-competitions.hotcrp.com — [poisoned-chalice.org](https://poisoned-chalice.org/)
- Timeline:
  - Stage 2 portal opened 17 Nov 2026.
  - Submission deadline 3 Dec 2026 AoE. One search summary said 4 Dec; the official site says 3 Dec.
  - Stage 2 evaluation ends 14 Dec 2026.
  - Reviewer response 16 Dec 2026.

  — [poisoned-chalice.org](https://poisoned-chalice.org/)
- Stage 1 develops against StarCoder2 with a live leaderboard, which is feedback only. In Stage 2 the selected notebook is re-run unmodified on the same evaluation data with an undisclosed decoder-only code LM, and only Stage 2 decides the final ranking. The Stage 2 model may differ in family, scale, tokenizer, vocabulary, context length, hidden dimension and layer count. All of these must be read dynamically. The model loads from a fixed path through transformers and the notebook outputs one continuous score per file — [poisoned-chalice.org/task](https://poisoned-chalice.org/task)
- Scoring: S_final = ½(AUC-ROC + S_novelty), where S_novelty = (1/|T|) Σ_{i∈M} (1 − k_i/N).
  - M = members flagged at 1% FPR
  - N = number of reference attacks (previous submissions plus baselines, fixed beforehand)
  - k_i = number of reference attacks that also catch member i
  - Tie-breaks, in order: lower inference time per sample, lower peak memory, earlier submission.

  — [poisoned-chalice.org/task](https://poisoned-chalice.org/task)
- Compute is 1×A100 80GB, 128GB RAM, 16 cores and 200GB storage, with 24h wall-clock in the official container on DelftBlue — [poisoned-chalice.org/task](https://poisoned-chalice.org/task)
- Data: per language, 50k train and 5k validation are released and 5k test is held out, for 300k samples in total. Members come from The Stack v2 (StarCoder2 training data). Non-members come from The Heap, deduplicated against it. Bag-of-words filtering and temporal-shift removal were applied — [poisoned-chalice.org/task](https://poisoned-chalice.org/task); [poisoned-chalice.org](https://poisoned-chalice.org/)
- Auxiliary models, reference corpora and supervised classifiers trained on Stage 1 labels are allowed. They must be attached as public Kaggle datasets before the deadline, declared in the report, and built only from provided data or public resources, with training scripts included — [poisoned-chalice.org/task](https://poisoned-chalice.org/task)
- The site warns that 2026 scores are not comparable to 2027 scores. Only the AUC component is comparable — [results-2026](https://poisoned-chalice.org/results-2026)

### Inferences
- The novelty term rewards catching members at 1% FPR that SERSEM, CalibratedProbs and the Loss/MinK/PAC baselines miss. A SERSEM-like probe would score well on AUC but low on novelty.
- The "public Kaggle dataset" requirement for auxiliary artifacts on poisoned-chalice.org/task appears to conflict with the user's memory notes, which say private uploads or links are OK per organizer answers. Confirm with the latest organizer FAQ.
- SERSEM's probes transferred from StarCoder2 to Mellum-4B (0.773 to 0.753), but only because probes were retrained or hooked per model dimension. A Stage 2 target with a different hidden size needs probes trained on the target model itself, so the signal must come from the target.

### Gaps
- I did not fetch the Kaggle competition page or the 2027 leaderboard. The number of 2027 teams and current scores are unknown.
- The CalibratedProbs paper (Berndt, Bekmyradov, Bach, Baltes) is not public, and I found no full citation.
- The FAQ page (internet access, label-leakage rulings) was not read.
- The organizers list only two 2026 submissions, so the size of the 2026 field is unclear.

## Q4. Code-specific signals: renaming, comment removal, AST-preserving transforms, syntax-aware weighting, license/header tokens, completion-based tests

### Takeaway
The code-specific signals that work are:
- syntax-aware token weighting that up-weights comments, string literals, long identifiers and TODOs and down-weights boilerplate (SERSEM)
- semantics-preserving perturbation consistency, such as renaming, dead code and debug prints (AdvPrompt-MIA, AST-PAC)
- identifier/element masking and completion (TraWiC)
- execution- or similarity-based features of generations (CGMIA)

Variable renaming is the single transformation most destructive to MI signal. I found no paper isolating license or header tokens as a membership signal.

### Cited Findings
- SERSEM weights comments and "multilingual slippage" at 10, TODO tags at 10, string literals at 5, linter errors at 5, long identifiers at 3 and syntax/boilerplate at 0.1. Its gain over the baselines is about 20 points or more in all 5 languages — [arXiv 2604.01147](https://arxiv.org/html/2604.01147)
- Variable renaming cuts MI success by 10.19% and has the largest causal effect. Combining transformations adds nothing (ICSE 2026) — [arXiv 2512.15468](https://arxiv.org/abs/2512.15468)
- AdvPrompt-MIA's perturbations are dead branches, redundant variables, renaming, debug prints and dead loops. Dead loops are the most informative and σ(CodeBERT similarity) is the top feature — [arXiv 2511.15107](https://arxiv.org/html/2511.15107)
- AST-guided perturbations (AST-PAC) help on large, complex files but under-mutate small ones. Membership is easier to detect on files with a high alphanumeric ratio and fewer AST nodes. Near-duplicate edits do not remove the signal — [arXiv 2602.13240](https://arxiv.org/html/2602.13240)
- TraWiC masks syntactic and semantic identifiers (variable/function names, strings, comments) and tests whether the model regenerates them — [arXiv 2402.09299](https://arxiv.org/html/2402.09299v4)
- CGMIA uses test pass rate, CodeBLEU, edit distance and perplexity over sampled generations. Dropping pass rate costs at most 0.05 — [arXiv 2609.09865](https://arxiv.org/html/2609.09865v1)
- CodeMI uses the rank of the ground-truth token rather than raw probability — [arXiv 2404.14296](https://arxiv.org/html/2404.14296)
- Comment stripping and whitespace removal are used in Heap deduplication, so comment-only differences count as duplicates — [arXiv 2501.09653v2](https://arxiv.org/html/2501.09653v2)
- Memorization in StarCoder is 65.33% "code logic", and duplication in training drives memorization — [arXiv 2308.09932](https://arxiv.org/pdf/2308.09932)

### Inferences
- Comments, string literals and rare identifiers are the high-entropy, author-specific parts of a file. Up-weighting them concentrates the memorization signal, which is consistent across SERSEM, TraWiC and the renaming results.
- Because Heap deduplication strips comments before hashing, members and non-members cannot differ only by comments. Comment-token signals therefore reflect genuine memorization, not near-copies.

### Gaps
- I found no study of license or header tokens (SPDX lines, copyright banners) as a membership signal. Note that Heap non-members are all copyleft-licensed by construction, a potential confound, but the bag-of-words filtering may have reduced this.
- I found no TPR@1%FPR numbers for any code-specific signal on StarCoder2 pretraining data.
