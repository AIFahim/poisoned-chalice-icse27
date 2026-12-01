# PC27 aux rank signals (precomputed auxiliary-model signals)

Companion to the weights dataset zhangchuang/pc27-aux-backbones (Submission Contract 04,
"The Poisoned Chalice of LLM Evaluation"). Contains per-sample rank-space signals computed
from the auxiliary backbones (StarCoder2-7b, Qwen2.5-Coder-3B, stable-code-3b,
DeepSeek-Coder-6.7b) and the Stage-1 target (StarCoder2-3B):

- xbb_<tag>_vmean.npz — hidden-state mean-pool signal
- xbb_<tag>_aux.npz — whitened-kNN geometric signal (best_NW256_K1)
- sc_vmean_c10.npz, aux_full_private.npz — Stage-1 target signals
- mink_target.npz — per-token NLL statistics (max_nll)

All signals are model-derived scores over the official validation set (row order aligned
by VA_IDS); they contain no labels. Supervision used at extraction time is Stage-1
released Competition Data only (Rule 5.d). Attached per Rule 04 and declared in the
Stage-2 report.
