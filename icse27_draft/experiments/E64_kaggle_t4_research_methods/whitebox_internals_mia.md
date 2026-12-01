# White-box and grey-box MIAs for LLMs that use model internals or training dynamics

Scope: methods that use weights, gradients, activations, attention, intermediate-layer predictions, fine-tuning or unlearning responses, or influence-style estimates to decide whether a sample was in pretraining data. Each entry gives the mechanism, compute cost, and reported numbers. The target setting is a ~3B decoder-only code model on one A100 80GB in 24 h, with ~49k labelled files and ~5k files to score.

General caveat for every section: many headline numbers come from WikiMIA, BookMIA, ArxivTection and BookTection. In those benchmarks members and non-members come from different time periods, so a classifier can partly pick up distribution shift rather than membership. The IID-style benchmarks (MIMIR / Pile train-vs-test, Pythia pretraining splits) and the Poisoned Chalice code data give much lower numbers. They are the ones relevant to us. (Duan et al., "Do Membership Inference Attacks Work on Large Language Models?", COLM 2024, https://arxiv.org/abs/2402.07841, and Das et al., "Blind Baselines Beat Membership Inference Attacks for Foundation Models", https://arxiv.org/abs/2406.16201, make this point. I cite them from prior knowledge and did not re-fetch them in this session.)

---

## 1. Gradient-based MIAs: gradient norm, per-layer gradients (GDS), curvature/sharpness (MoPe), Hessian/influence

### Takeaway
Gradient features with a supervised classifier are the strongest family on IID pretraining splits. Pandora's White-Box raised Pythia pretraining MIA from AUC 0.534 (LOSS) to 0.786, and TPR@1%FPR from 0.55% to 12.6-24.3%. GDS reports MIMIR average AUC 0.70 vs 0.53-0.60 for output-score baselines, including 0.91 on the Pile GitHub subset with LLaMA-7B. It needs about one forward+backward pass per sample, roughly 1 s at 7B. Unsupervised perturbation/curvature scores (MoPe) give only small gains at the >=1B scale.

### Cited Findings
**Pandora's White-Box (Wang, Wang, Li, Neel, arXiv:2402.17012, 2024)**: [Source](https://arxiv.org/html/2402.17012v3)
- Method: supervised logistic regression (LogReg) and NN classifiers on **layer-wise gradient-norm features**, including the input-embedding gradient. Trained on 10,000 labelled members (training points) and 10,000 non-members (test points). [Source](https://arxiv.org/html/2402.17012v3)
- Among unsupervised gradient norms, only GradNorm-infinity on the input-embedding gradient works well. [Source](https://arxiv.org/html/2402.17012v3)
- Grey-box "ModelStealing" variant: recovers the embedding-projection layer from logits up to symmetry, then classifies on that layer's gradient after a Johnson-Lindenstrauss projection to 512 dims. [Source](https://arxiv.org/html/2402.17012v3)
- Pythia pretraining-data results (Table 8; caption says 11B, figure says 1B, so the paper is inconsistent on model size):

| MIA | AUC | TPR@0.5%FPR | TPR@1%FPR | TPR@5%FPR |
|---|---|---|---|---|
| LOSS | 0.534 | 0.0025 | 0.0055 | 0.0415 |
| LogReg (white-box grads) | 0.786 | 0.0545 | 0.126 | 0.335 |
| NN (white-box grads) | 0.777 | 0.220 | 0.243 | 0.325 |
| ModelStealing (grey-box) | 0.694 | 0.0115 | 0.019 | 0.084 |
[Source](https://arxiv.org/html/2402.17012v3)
- The text reports NN at 22% TPR@0.5%FPR, over 100x LOSS. [Source](https://arxiv.org/html/2402.17012v3)
- Compute: one A100 80GB. Pretrained-model MIAs took about 3 A100 GPU-days over the whole Pythia suite (70M-6.9B). [Source](https://arxiv.org/html/2402.17012v3)
- Fine-tuned setting: the loss ratio of fine-tuned vs pretrained model is "nearly perfect" as an MIA. [Source](https://arxiv.org/html/2402.17012v3)

**GDS: "From Unfamiliar to Familiar: Detecting Pre-training Data via Gradient Deviations in LLMs" (Zhang, Wang, Zhang, Zheng, Lan; arXiv:2603.04828, Mar 2026, Beihang/Tsinghua)**: [Source](https://arxiv.org/html/2603.04828)
- Hypothesis: training moves samples from unfamiliar to familiar. Familiar samples have smaller update magnitudes, different update locations, and more sharply concentrated neuron activation. [Source](https://arxiv.org/abs/2603.04828)
- Method: attach LoRA (r=16, alpha=32) to q,k,v,o,gate,up,down in all layers. Do one forward/backward pass per sample. Use only the **LoRA_B gradients**, since LoRA_A gradients are zero at init. Compute 8 statistics per matrix:
  - magnitude: Abs_Mean, Row_Mean_Max
  - position: Row_Ecc, Col_Ecc of the top-10% elements
  - concentration: 10p_Ratio, Sparsity (<1e-6), Std, Row_Mean_Std

  An MLP (128-64, Adam lr 1e-3, BCE, early stopping) is trained on 30% of the data and tested on 70%. Max length is 256 tokens for WikiMIA and 512 elsewhere. [Source](https://arxiv.org/html/2603.04828)
- Compute (LLaMA-7B, bf16, per sample): PPL 70 ms, FSD 760 ms, GDS 1001 ms. Peak memory is about 13 GB for GDS and 16 GB for FSD. [Source](https://arxiv.org/html/2603.04828)
- AUROC / TPR@5%FPR, LLaMA-7B: [Source](https://arxiv.org/html/2603.04828)

| Dataset | GDS | FSD | Min-K%++ |
|---|---|---|---|
| WikiMIA | 0.96 / 0.84 | 0.92 / 0.41 | 0.82 / 0.22 |
| ArxivTection | 0.97 / 0.85 | 0.94 / 0.81 | 0.83 / 0.22 |
| BookTection | 0.98 / 0.92 | 0.92 / 0.55 | 0.63 / 0.15 |
| BookMIA | 0.99 / 0.99 | 0.98 / 0.91 | 0.58 / 0.20 |

- **MIMIR (IID Pile splits), LLaMA-7B, average AUROC:** GDS 0.70 vs Min-K 0.60, PPL 0.59, Zlib 0.58, FSD 0.55, Min-K%++ 0.53. Per subset: **GitHub 0.91**, DM Math 0.95, PubMed Central 0.82. [Source](https://arxiv.org/html/2603.04828)
- GDS does not win everywhere. On WikiMIA with Neo-2.7B it scores 0.90 / 0.60 vs FSD 0.92 / 0.77. [Source](https://arxiv.org/html/2603.04828)
- With only 10% of the training data it still beats Min-K%++ (Table 9). A semi-supervised variant using 310 pseudo-labels from Min-K%++ gets 0.86 / 0.40 on WikiMIA. [Source](https://arxiv.org/html/2603.04828)
- Cross-dataset transfer is weak. Arxiv->WikiMIA 0.66, Wiki->Arxiv 0.68 (FSD 0.52 / 0.58). Mixed training 0.95. The classifier is dataset-specific. [Source](https://arxiv.org/html/2603.04828)

**MoPe: Model Perturbation-based privacy attacks (Li, Wang, Wang, Neel; EMNLP 2023, arXiv:2310.14369)**: [Source](https://arxiv.org/abs/2310.14369)
- Score: E_eps~N(0, sigma^2 I)[loss(x, theta+eps) - loss(x, theta)]. This is a Hutchinson estimate of the **trace of the Hessian** w.r.t. parameters, i.e. a sharpness/curvature measure. [Source](https://arxiv.org/pdf/2310.14369)
- Compute: n=20 perturbed models for Pythia <=2.8B and n=10 for 6.9B/12B, so 10-20 extra forward passes per sample plus re-noising the weights. Best sigma was about 0.01 for 1B, and 0.005 for the larger models. [Source](https://arxiv.org/pdf/2310.14369)
- Pythia pretraining data (Table 1), AUC / TPR@25%FPR / TPR@5%FPR: [Source](https://arxiv.org/pdf/2310.14369)
  - 410M: MoPe 0.650 / 0.411 / 0.072; LOSS 0.513 / 0.167 / 0.028
  - 2.8B: MoPe 0.565 / 0.280 / 0.040; LOSS 0.504 / 0.161 / 0.021; DetectGPT 0.510
  - 6.9B: MoPe 0.522; LOSS 0.523
  - 12B: MoPe 0.516; LOSS 0.525

  The gains shrink to nothing at >=6.9B. Ensembling MoPe+LOSS at 12B moves AUC from about 0.52 to 0.544. [Source](https://arxiv.org/pdf/2310.14369)
- The paper finds that some extractable training points have only average loss but high MoPe, so curvature carries information the loss does not. [Source](https://arxiv.org/abs/2310.14369)

**G-Drift MIA (Ranjan, Grover, Lin, Polyzou; arXiv:2604.00419, 2026; repo name suggests ICPR 2026)**: [Source](https://arxiv.org/html/2604.00419v1)
- One gradient-ascent step per sample (lr 1e-2). Measures drift in loss, true-token logit, projection of the final-layer hidden state onto a random unit vector, and the L2 drift of the hidden state. Logistic regression is trained on these 7 features. Parameters are restored after each sample. Cost is forward + backward + forward. [Source](https://arxiv.org/html/2604.00419v1)
- AUC on WikiMIA: 0.960 (Llama-3.2-1B), 0.999 (Gemma-3-4B), 0.9998 (GPT-Neo-2.7B), vs Min-K% about 0.84-0.85. No TPR@low FPR, and no comparison to Min-K%++ or FSD. Uses a Q&A-format setup of 1,000 instances per dataset. [Source](https://arxiv.org/html/2604.00419v1)

### Inferences
- For a 3B model at 512-1024 tokens, one forward+backward pass with LoRA_B gradient statistics should take roughly 0.3-0.6 s/file on an A100. This scales from GDS's 1.0 s at 7B. ~54k files (49k train + 5k test) would take about 5-9 GPU-hours. That is feasible in 24 h, though subsampling the train set (e.g. 15-20k) leaves margin.
- On IID splits, gradient features with a supervised classifier gave the biggest jumps found anywhere in this survey: Pandora AUC +0.25 over LOSS; GDS MIMIR-GitHub 0.91. This is the most promising "reverse the model" direction for code.
- MoPe-style curvature is cheap to add as one more feature (a few noisy forward passes). Alone, though, it is near-chance for >=1B models.

### Gaps
- I found no paper applying classical influence functions (EK-FAC / TracIn) or explicit loss-landscape sharpness (SAM-style) as a pretraining-data MIA with reported numbers.
- GDS is a self-reported preprint with no independent replication. Its cost figure is for one WikiMIA sample, which is short.
- GDS's MIMIR numbers include no TPR@1%FPR.

---

## 2. Activation, probe, attention and logit-lens methods (LUMIA, SERSEM, probing, memTrace, AttenMIA)

### Takeaway
Probes on mean-pooled hidden states from middle layers are the best-documented method on code. SERSEM (LUMIA-style probes plus weighted token scoring) won the Poisoned Chalice competition: dev AUC 0.79 and final 0.773 on StarCoder2-3B, 0.753 on held-out Mellum-4B, vs about 0.59 for LOSS/Min-K. Attention-feature classifiers (AttenMIA) and hidden-state+attention random forests (memTrace) report MIMIR GitHub AUC of 0.77-1.0 on Pythia. Intermediate layers consistently beat the final layer.

### Cited Findings
**LUMIA (Ibanez-Lissen, Gonzalez-Manzano, de Fuentes, Anciaux, Garcia-Alfaro; arXiv:2411.19876; ESORICS 2025)**: [Source](https://arxiv.org/html/2411.19876v3); venue per [IP Paris portal](https://researchportal.ip-paris.fr/en/publications/lumia-linear-probing-forunimodal-andmultimodal-membership-inferen/)
- One small MLP ("linear") probe per layer on the **token-mean activation** after each transformer block. 80/20 split, Adam lr 1e-3, up to 100 epochs with early stopping. 1,000 members + 1,000 non-members per dataset. [Source](https://arxiv.org/html/2411.19876v3)
- Models: Pythia 70M-12B (dedup and non-dedup), GPT-Neo 125M-2.7B, LLaVA-OneVision. [Source](https://arxiv.org/html/2411.19876v3)
- AUC vs best prior: WikiMIA 0.99 vs 0.839; Gutenberg 0.98 vs 0.856; ArXiv-CS 0.842 vs 0.673; ArXiv-Math 0.646 vs 0.574. **MIMIR GitHub (Pythia-dedup-12B, 13-gram 0.8): 0.770 vs LOSS 0.678**; Pile-CC 0.600 vs 0.516. Average unimodal gain is +15.71% AUC. No TPR@low FPR is reported. [Source](https://arxiv.org/html/2411.19876v3)
- Best layers:
  - Pythia, temporally biased sets: layers about 3-5
  - Pythia, n-gram/IID (MIMIR) sets: about layer 10 and layers 15-18
  - GPT-Neo: deeper, about 10 and 25

  [Source](https://arxiv.org/html/2411.19876v3)

**SERSEM (Dikici, Kara, Caglar, Tuzun, Sav, Bilkent; arXiv:2604.01147; FSE'26 Companion, Poisoned Chalice entry)**: [Source](https://arxiv.org/html/2604.01147v1)
- Two signals:
  - **Token scoring:** z-scored true-token logits passed through a sigmoid. A character-level weight mask from tree-sitter AST, spellcheck and linting sets weights from 0.1 (boilerplate) to 10.0 (comments, TODO/FIXME).
  - **Activation probes:** mean and entropy-weighted pooled activations go to LUMIA-style MLP probes. The top-5 layer probes are ensembled.

  [Source](https://arxiv.org/html/2604.01147v1)
- Data: Poisoned Chalice dev set, members from The Stack v2 and non-members from The Heap. 5 languages, 5,000/language for probe training and 5,000/language for inference. [Source](https://arxiv.org/html/2604.01147v1)
- AUC on StarCoder2-3B: **overall 0.7913** vs Loss 0.5881, Min-K% 0.5931, PAC 0.4712. By language: Go 0.812, Java 0.774, Python 0.807, Ruby 0.816, Rust 0.740. StarCoder2-7B overall 0.7867. No TPR@low FPR. Developed on a TITAN RTX 24GB; the final run targets an A100 in bf16 within 12 h. [Source](https://arxiv.org/html/2604.01147v1)
- Competition report ("The Poisoned Chalice of LLM Evaluation Report", arXiv:2607.07481):
  - SERSEM scored final AUC **0.773 on StarCoder2-3B** and **0.753 on held-out Mellum-4B**.
  - CalibratedProbs scored 0.591 (dev 0.66).
  - Organiser baselines on StarCoder2-3B: MKP 0.597, LOSS 0.594, PAC 0.563.
  - Other methods on Mellum-4B scored 0.568-0.613.
  - The organisers concluded that simple likelihood signals were insufficient, and that truncation to 200-300 tokens hurt.

  [Source](https://arxiv.org/html/2607.07481)

**Probing LMs for Pre-training Data Detection (Liu et al., ACL 2024, 2024.acl-long.86, arXiv:2406.01333)**: [Source](https://arxiv.org/html/2406.01333v1); [ACL](https://aclanthology.org/2024.acl-long.86)
- Fine-tunes a *proxy* copy of the target on a small member set (full FT, 2 epochs, one batch). Trains a logistic-regression probe on the **last-token** hidden state at a validation-selected layer, with a prompt template. Applies the probe to the original target's activations. Uses 100-200 real or synthetic training examples. [Source](https://arxiv.org/html/2406.01333v1)
- AUC: WikiMIA Pythia-2.8B 69.8 vs best baseline 65.5. ArxivMIA TinyLLaMA 57.1-59.2 vs about 54.8. ArxivMIA OpenLLaMA-13B 60.0-60.3 vs 55.9. Average TPR@5%FPR is 11.8 (best). A LoRA proxy was worse than full FT (62.7 vs 74.3 on WikiMIA/TinyLLaMA). [Source](https://arxiv.org/html/2406.01333v1)

**memTrace / "Neural Breadcrumbs" (Makhija et al., EACL 2026 long 262, arXiv:2509.05449)**: [Source](https://arxiv.org/html/2509.05449v1); [ACL](https://aclanthology.org/2026.eacl-long.262)
- Features:
  - **Layer transitions:** L2 distance between consecutive hidden states, cosine stability, normalized surprise.
  - **Per-layer prediction confidence (logit-lens-like):** entropy, top-1 confidence, top-1/top-2 gap, confidence stability.
  - **Attention:** entropy, concentration, sparsity, per-head focus, previous-token bias, mean attention distance.

  Each is aggregated with mean/min/max/std/argmin/argmax. A tuned random forest is trained on 1,000+1,000 per MIMIR domain, with an 80/20 split. [Source](https://arxiv.org/html/2509.05449v1)
- **MIMIR GitHub AUC (Pythia 70M/410M/1B/6.9B): 0.67 / 0.70 / 0.73 / 0.77**, vs MIA-Tuner 0.60-0.73 and FSD(PPL) 0.37-0.47. Wikipedia reaches up to 0.89 and arXivTection up to 0.94. Average 0.85 across benchmarks. No TPR@low FPR. [Source](https://arxiv.org/html/2509.05449v1)
- Middle layers give the best single-layer AUC and the final layer is worst. The learned rules mix early, middle and late layers. [Source](https://arxiv.org/html/2509.05449v1)

**AttenMIA (Zaree, Al Mamun, Dong, Abu-Ghazaleh, Alouani; arXiv:2601.18110, Jan 2026)**: [Source](https://arxiv.org/html/2601.18110)
- Features come from all layers' and heads' attention maps:
  - **Transitional:** correlation, Frobenius distance and row-wise KL between adjacent layers; barycenter drift.
  - **Perturbation:** per-head KL concentration shift under 3 input perturbations (prefix insertion, token dropping, token replacement).

  An MLP classifier is trained with 5-fold CV on gold labels. No compute numbers are given. Four forward passes per sample (one clean, three perturbed) are implied. [Source](https://arxiv.org/html/2601.18110)
- WikiMIA-32, LLaMA-13B: AUC 99.6, **TPR@1%FPR 87.9**, vs ReCaLL 92.2 / 13.3 and Min-K%++ 84.8 / 10.4. [Source](https://arxiv.org/html/2601.18110)
- **MIMIR (IID):**
  - Pythia-6.9B GitHub AUC 1.0 (perturbed variant) and 0.89 (transitional), vs PPL 0.88.
  - Pythia-1.4B average AUC 0.83 vs PPL 0.69.
  - **Average TPR@1%FPR 41.6 / 50.4 / 51.4** (1.4B / 2.8B / 6.9B), vs PPL 16.6 / 14.9 / 16.9.

  [Source](https://arxiv.org/html/2601.18110)
- Aggregating all 24 layers gives the best AUC, and deeper layers separate better. The prose and table averages are slightly inconsistent (47.8% in the text). [Source](https://arxiv.org/html/2601.18110)

**Logit lens / tuned lens**
- MemLens (arXiv:2509.20909) uses the logit lens on intermediate hidden states to detect contamination of numeric answers. Early layers already carry memorization cues, but aggregating across depth is most reliable. It targets benchmark contamination, not pretraining MIA AUC. [Source](https://arxiv.org/html/2509.20909v1)
- memTrace's per-layer entropy/confidence features are the nearest logit-lens-style MIA features with reported MIMIR numbers (above). [Source](https://arxiv.org/html/2509.05449v1)

### Inferences
- All activation/attention methods need only forward passes with hooks: about 0.05-0.15 s/file for 3B at 1-2k tokens. Scoring 54k files is a few GPU-hours. Attention maps at long contexts are memory-heavy, so per-head summary stats should be computed on the fly. Eager attention is required, not FlashAttention/SDPA, because fused kernels do not return attention weights.
- SERSEM is the only method with numbers on this exact task. Middle-layer mean-pooled probes plus weighted token scores reached 0.77-0.79. AttenMIA and memTrace feature families (attention entropy and concentration, layer-to-layer drift, per-layer logit-lens confidence) are natural extra feature blocks to stack on top.
- The MIMIR GitHub results (memTrace 0.77, LUMIA 0.77, GDS 0.91, AttenMIA up to 1.0 on Pythia-6.9B) suggest that code is relatively leaky for internal-signal methods compared with other Pile domains. Note, though, that MIMIR's 13-gram-0.8 split still leaves n-gram overlap.

### Gaps
- No paper reports JSD between logit-lens or tuned-lens intermediate distributions and the final distribution as a pretraining MIA with numbers. The tuned lens has not been used for MIA.
- "Computational Reality Monitoring" (surfaced by search, compared against gradient, attention and logit-lens baselines) was not read. I could not confirm its arXiv ID or numbers.
- LUMIA, SERSEM and memTrace report no TPR@1%FPR.

---

## 3. Training-dynamics and fine-tuning-response methods (FSD, unlearning/relearning, gradient ascent, SPV-MIA)

### Takeaway
FSD (fine-tune on known non-members, then measure the score shift) gives huge gains on temporally shifted benchmarks but almost none on the Pile GitHub subset: Pythia-6.9B PPL AUC 0.509 -> 0.548. memTrace even measured FSD(PPL) below chance on MIMIR GitHub (0.37-0.47). Per-sample "nudge" methods are cheaper and report stronger numbers, though only on shifted benchmarks. These include one gradient-ascent step (G-Drift), a LoRA gradient without an update (GDS), and the Liu et al. proxy that fine-tunes on members. SPV-MIA applies to fine-tuned models, not pretraining.

### Cited Findings
**FSD: "Fine-tuning can Help Detect Pretraining Data from LLMs" (Zhang, Zhang, Jing, Wei; arXiv:2410.10880; ICLR 2025 per task brief, not shown on the arXiv page)**: [Source](https://arxiv.org/abs/2410.10880)
- LoRA fine-tune (3 epochs, bs 8, lr 1e-3 cosine) on a few hundred **same-domain non-members**. Score = base score minus fine-tuned score. Non-member scores drop more than member scores. [Source](https://arxiv.org/html/2410.10880v2)
- LLaMA-7B AUC: [Source](https://arxiv.org/html/2410.10880v2)
  - WikiMIA PPL 0.64 -> 0.92; ArXivTection 0.68 -> 0.92
  - BookMIA Zlib 0.474 -> 0.999
  - TPR@5%FPR on ArXivTection PPL 0.10 -> 0.81
- **Pile GitHub (Pythia-6.9B): PPL 0.509 -> 0.548; Zlib 0.491 -> 0.562; Min-K% 0.513 -> 0.551.** The Pile average for PPL goes 0.503 -> 0.625. Fine-tuning on out-of-domain non-members hurts (0.68 -> 0.52). [Source](https://arxiv.org/html/2410.10880v2)
- Cost: one LoRA run plus a second scoring pass. GDS measured 760 ms/sample at 7B. [Source](https://arxiv.org/html/2603.04828)
- memTrace's MIMIR GitHub table lists FSD(PPL) at 0.46 / 0.47 / 0.42 / 0.37 for Pythia 70M-6.9B. [Source](https://arxiv.org/html/2509.05449v1)

**Gradient-ascent / unlearning response**
- G-Drift: one gradient-ascent step per sample changes member representations more than non-member ones. Features go to a logistic-regression classifier. WikiMIA AUC 0.96-0.9998 on 1B-4B models (details in section 1). [Source](https://arxiv.org/html/2604.00419v1)
- CatShift (arXiv:2506.06057) is a *dataset-level*, label-only method. It fine-tunes the target on part of a suspicious dataset and checks whether forgotten content is recalled more readily. It does not score individual samples. [Source](https://arxiv.org/html/2506.06057v1)
- REMIND and FUMA target *unlearned* data (detecting forget-set residue), not pretraining membership. [Source](https://arxiv.org/html/2511.04228v1)
- "Identifying Unlearned Data in LLMs via MIAs" (EMNLP 2025) is about auditing unlearning. [Source](https://preview.aclanthology.org/setup/2025.emnlp-main.551)

**Member-proxy fine-tuning (Liu et al., ACL 2024)**: fine-tunes the target on known members and trains a probe on the shift. Numbers are in section 2. [Source](https://arxiv.org/html/2406.01333v1)

**SPV-MIA (Fu et al., NeurIPS 2024, arXiv:2311.06062)**: [Source](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f36ad694188bb4c4bbbd61e2038e069e-Abstract.html)
- Prompts the target to generate a reference dataset, fine-tunes a reference model on it, and calibrates with a probabilistic-variation (neighbour-curvature) score. Average AUC 0.924 and average TPR@1%FPR 46.9%. These are against **fine-tuned** LLMs, not pretraining data. [Source](https://arxiv.org/html/2311.06062v4)
- In G-Drift's pretraining-style WikiMIA comparison, SPV-MIA and PETAL sat at about 0.42-0.62 AUC. [Source](https://arxiv.org/html/2604.00419v1)

**Weight-space directions**: the "LoRA_B gradient" in GDS is itself a weight-space direction per sample. Pandora's JL-projected gradients are the closest "weight-space embedding" classifier. [Source](https://arxiv.org/html/2603.04828); [Source](https://arxiv.org/html/2402.17012v3)

### Inferences
- For code with IID-like member/non-member construction, FSD-style shared fine-tuning looks weak (GitHub +0.04 AUC, or negative). Per-sample gradient features look more promising (GDS GitHub 0.91 on LLaMA-7B; MIMIR average +0.10-0.17 over output scores).
- A per-file "relearning speed" feature costs one forward+backward plus one forward per step: loss drop after k small SGD steps on the file itself. G-Drift does this with k=1. It fits the budget for ~54k files at 3B only with short k (1-2) and truncated context.

### Gaps
- I found no paper that measures multi-step **relearning speed** on the candidate sample itself as a pretraining MIA with reported numbers. G-Drift (1 ascent step) is the closest.
- No reported numbers for unlearning-a-sample-then-measure-loss-change as a *pretraining* MIA.
- FSD's ICLR 2025 acceptance is not shown on the arXiv page I fetched.

---

## 4. Supervised classifiers on many internal features: gain over single scores, especially TPR@1%FPR

### Takeaway
Almost every strong white-box method above is a supervised classifier on many features, so labelled data is the key enabler. On IID splits, TPR@1%FPR gains are large relative to single scores:
- Pandora: LOSS 0.55% -> 12.6-24.3%
- AttenMIA MIMIR average: PPL about 15-17% -> 42-51%

AUC gains are +0.1 to +0.25. Transfer across datasets and models is the main weakness: GDS cross-dataset AUC is about 0.66-0.68, though SERSEM dropped only 0.79 -> 0.753 on a held-out model.

### Cited Findings
- Pandora's White-Box: the supervised gradient-norm classifier uses 10k+10k labels. AUC 0.534 -> 0.786. TPR@1%FPR 0.0055 -> 0.126 (LogReg) / 0.243 (NN). TPR@0.5%FPR 0.0025 -> 0.22. [Source](https://arxiv.org/html/2402.17012v3)
- AttenMIA: average MIMIR TPR@1%FPR 41.6-51.4% vs PPL 14.9-16.9%, ReCaLL 19.2-20.0%, PETAL 12.4-14.4%. [Source](https://arxiv.org/html/2601.18110)
- GDS: TPR@5%FPR 0.84-0.99 vs Min-K%++ 0.15-0.22 on shifted benchmarks. With 10% of the training data it still beats Min-K%++. Cross-dataset transfer is 0.66-0.68 AUC. [Source](https://arxiv.org/html/2603.04828)
- SERSEM: 5k labelled files per language for probes. AUC 0.79 vs 0.59 single scores. 0.753 on the held-out Mellum-4B in the final evaluation. [Source](https://arxiv.org/html/2604.01147v1); [Source](https://arxiv.org/html/2607.07481)
- memTrace: a random forest on about 100 hidden-state and attention aggregates, 2k labels per domain. MIMIR GitHub 0.77 at 6.9B. [Source](https://arxiv.org/html/2509.05449v1)
- Liu et al. probe: generalises from WikiMIA to ArxivMIA poorly (74.3 -> 51.8). [Source](https://arxiv.org/html/2406.01333v1)
- The Poisoned Chalice organisers flag the precision/recall trade-off at low FPR as an open concern. The competition used AUC only. [Source](https://arxiv.org/html/2607.07481)

### Inferences
- With ~49k labelled files (10x Pandora's set, and far more than any other paper), a stacked classifier over feature blocks is well supported. Candidate blocks:
  - (a) mean/entropy-pooled middle-layer activations
  - (b) per-layer logit-lens entropy/confidence
  - (c) attention entropy/concentration and layer drift
  - (d) LoRA_B gradient stats or gradient norms
  - (e) output scores such as Min-K%++
- The literature shows the biggest TPR@1%FPR jumps come from gradient and attention feature blocks, not from adding more output scores.
- Because the final test uses a hidden model (per project memory), features should be per-model-normalised statistics: z-scores, ranks, per-layer relative depth. Raw activation vectors are model-specific and need the probe retrained on the target. SERSEM's small dev-to-held-out drop (0.79 -> 0.753) is evidence that probe-type methods retrained per model still transfer as a *recipe*.

### Gaps
- No paper reports a head-to-head ablation of gradient vs activation vs attention feature blocks on the same code data. Relative value for StarCoder2/Mellum-class models is untested.
- No TPR@1%FPR numbers exist for any code-model white-box MIA.
