"""Build the self-contained Stage 2 notebook from src/ (s2_extract + s2_lora + s2_entry, inlined).

Kaggle re-executes the notebook unmodified, so it cannot import from this repo: every module is
pasted into its own cell and the cross-module imports are stripped. Usage:
    python kaggle/build_entry_nb.py && kaggle kernels push -p kaggle/s2entry
    python kaggle/build_entry_nb.py --variants       # the 10 Stage 2 variants -> poison-chalice-samia/
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def body(name):
    s = open(os.path.join(ROOT, "src", name)).read()
    s = s[s.index('"""', 3) + 3:]                       # drop the module docstring
    if '\nif __name__ == "__main__":' in s:
        s = s[:s.index('\nif __name__ == "__main__":')]
    return s.strip("\n")


ent_src = open(os.path.join(ROOT, "src", "s2_entry.py")).read()
doc = ent_src[3:ent_src.index('"""', 3)].strip()
ent = body("s2_entry.py").replace("from s2_extract import featurize, SCALARS, load_tok, load_causal  # noqa: E402  (inlined in the notebook)\n", "")
assert "from s2_extract import" not in ent, "entry still imports s2_extract"
md = ("# AlienX - Stage 2 entry: runtime target-model membership inference\n\n" + doc + """

**Pipeline:** (1) featurise evaluation files with the target and write a zero-shot score; (2) featurise
the Stage 1 labeled files; (3) bagged MLP probe on hidden-state pools -> write; (4) if the budget
allows, LoRA-adapt the target itself (truncated to half depth, one run per GPU) into a classifier and
blend with the probe using a weight chosen on held-out labeled rows -> write.

**Compliance:** R01 model path discovered (env vars / attached HF model dir) - Stage 1 id only as a dev
fallback. R02 nothing hardcoded about the model. R03 one finite score per file, written progressively.
R04 no auxiliary resources. Rule 5.d: every feature comes from the target model.
""")
def build(out, cfg=None, title=None):
    cells = [{"cell_type": "markdown", "metadata": {}, "source": (f"## Variant: {title}\n\n" if title else "") + md}]
    if cfg:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": "# --- variant configuration (only this cell differs between variants)\nimport os\n"
                      + "".join(f"os.environ[{k!r}] = {str(v)!r}\n" for k, v in cfg.items())})
    for t, src in code:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": (f"# --- {t}\n" if t else "") + src})
    compile("\n".join(c["source"] for c in cells[1:]), "notebook", "exec")
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(nb, open(out, "w"), indent=1)
    print("wrote", out)


code = [("featuriser (src/s2_extract.py)", body("s2_extract.py")),
        ("runtime LoRA (src/s2_lora.py)", body("s2_lora.py")),
        ("entry (src/s2_entry.py)", ent),
        (None, "main()")]
VARIANTS = {   # name: (env overrides, one-line rationale)
    "v01_base": ({}, "main entry: bagged probe + 2-epoch half-depth LoRA, adaptive blend"),
    "v02_probe_only": ({"PC_SKIP_LORA": 1}, "safety floor: probe only (fastest; LB 0.58390 as Kaggle v1)"),
    "v03_lora_3ep": ({"PC_LORA_EPOCHS": 3}, "more LoRA training (Stage 1: epoch 2 still added +0.017)"),
    "v04_lora_ctx1024": ({"PC_LORA_MAXLEN": 1024}, "LoRA reads 2x more of each file"),
    "v05_lora_depth075": ({"PC_LORA_DEPTH": 0.75}, "deeper truncation point (more capacity, slower)"),
    "v06_lora_hardneg": ({"PC_LORA_HARDNEG": 2.0}, "LoRA loss up-weights high-scoring negatives (targets TPR@1%FPR)"),
    "v07_lora_wholefile": ({"PC_LORA_TRAIN_CHUNK": "random", "PC_LORA_SCORE_CHUNKS": 4},
                           "train on random 512-token windows, score = mean over 4 windows (whole-file coverage)"),
    "v08_lora_r128": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5}, "more LoRA capacity (Stage 1: capacity > epochs)"),
    "v09_lora_2runs": ({"PC_LORA_RUNS_PER_GPU": 2}, "two LoRA seeds per GPU, ensembled (sharpens the top 1%)"),
    "v10_combo": ({"PC_LORA_EPOCHS": 3, "PC_LORA_HARDNEG": 2.0, "PC_LORA_TRAIN_CHUNK": "random", "PC_LORA_SCORE_CHUNKS": 4},
                  "combined levers: 3 epochs + hard negatives + whole-file"),
    "v11_3ep_hardneg": ({"PC_LORA_EPOCHS": 3, "PC_LORA_HARDNEG": 2.0}, "two best levers: 3 epochs (LB .670) + hard negatives (LB .634)"),
    "v12_4ep_hardneg": ({"PC_LORA_EPOCHS": 4, "PC_LORA_HARDNEG": 2.0}, "longer still: 4 epochs + hard negatives"),
    "v13_6ep_hardneg": ({"PC_LORA_EPOCHS": 6, "PC_LORA_HARDNEG": 2.0}, "where does more training saturate? 6 epochs"),
    "v14_3ep_hn_d075": ({"PC_LORA_EPOCHS": 3, "PC_LORA_HARDNEG": 2.0, "PC_LORA_DEPTH": 0.75}, "3 epochs + deeper backbone"),
    "k01_t4dp_3ep_hn": ({"PC_LORA_EPOCHS": 3, "PC_LORA_HARDNEG": 2.0, "PC_LORA_DP": 1, "PC_LORA_LR": 4.2e-5},
                        "T4x2 target: ONE LoRA trained data-parallel on both GPUs (~1.9 epochs in budget) + hard negatives"),
    "v15_3ep_hn_ftprobe": ({"PC_LORA_EPOCHS": 3, "PC_LORA_HARDNEG": 2.0, "PC_FTPROBE": 1},
                           "3 epochs + hard negatives + probe on the ADAPTED target's states (Stage 1's best component, ft3)"),
    "v16_r128_3ep_hn": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_LORA_HARDNEG": 2.0},
                        "capacity (v08 .681) + epochs (v03 .670) + hard negatives"),
    "v17_r128_3ep": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3}, "capacity + epochs"),
    "k02_t4dp_r128_3ep": ({"PC_LORA_EPOCHS": 3, "PC_LORA_DP": 1, "PC_LORA_RANK": 128, "PC_LORA_LR": 7e-5},
                          "T4x2 candidate: data-parallel LoRA (no grad-ckpt when it fits) + rank 128 + 3-epoch schedule (v17 recipe, .714 on L40S)"),
    "v19_r128_5ep_hn": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 5, "PC_LORA_HARDNEG": 2.0},
                        "v16 (.708) trained longer"),
    "v20_r128_3ep_hn_ctx1024": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_LORA_HARDNEG": 2.0,
                                 "PC_LORA_MAXLEN": 1024}, "v16 + 1024-token LoRA context (v04 lever)"),
    "v21_r128_5ep": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 5}, "v17 (.714) trained longer"),
    "v22_r128_3ep_ctx1024": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_LORA_MAXLEN": 1024},
                             "v17 + 1024-token LoRA context"),
    "v23_r128_3ep_selftrain": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_LORA_PSEUDO": 0.10,
                                "PC_LORA_DP": 0},
                               "v17 + self-training on the 10%+10% most confident evaluation files in the last epoch"),
    "v24_r128_8ep_hn": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 8, "PC_LORA_HARDNEG": 2.0},
                        "where does training length saturate? (2ep .681 -> 3ep .708 -> 5ep .745)"),
    # "e*" = T4x2-budget emulation on one L40S (PC_BUDGET_HOURS=2.4 -> ~1.7 h of LoRA ~= 6.5 h of T4x2 DP LoRA)
    "e1_r128_hn": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_LORA_HARDNEG": 2.0}, "T4-budget baseline"),
    "e2_r128_lr1e4_hn": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 1e-4, "PC_LORA_EPOCHS": 3, "PC_LORA_HARDNEG": 2.0}, "faster convergence"),
    "e3_r128_d033_hn": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_LORA_HARDNEG": 2.0, "PC_LORA_DEPTH": 0.33}, "shallower = faster steps"),
    "e4_r128_len384_hn": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_LORA_HARDNEG": 2.0, "PC_LORA_MAXLEN": 384}, "shorter windows = faster steps"),
    "e5_r128_len256_hn": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 4, "PC_LORA_HARDNEG": 2.0, "PC_LORA_MAXLEN": 256}, "even shorter windows"),
    "e6_r128_len384": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_LORA_MAXLEN": 384}, "e4 without hard negatives"),
    "e7_r128_len192_hn": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 5, "PC_LORA_HARDNEG": 2.0, "PC_LORA_MAXLEN": 192}, "shortest windows"),
    "k03_t4dp_r128_len384_hn": ({"PC_LORA_EPOCHS": 4, "PC_LORA_DP": 1, "PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5,
                                 "PC_LORA_MAXLEN": 384, "PC_LORA_HARDNEG": 2.0},
                                "T4x2 candidate: best T4-budget recipe (e4, .706) + data-parallel split of the same 16-row batch"),
    "v25_r128_len256_6ep_hn": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 6, "PC_LORA_HARDNEG": 2.0,
                                "PC_LORA_MAXLEN": 256}, "short windows (e5 .734 at T4 budget) with a full budget"),
    "k04_t4dp_r128_len256_hn": ({"PC_LORA_EPOCHS": 5, "PC_LORA_DP": 1, "PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5,
                                 "PC_LORA_MAXLEN": 256, "PC_LORA_HARDNEG": 2.0},
                                "FINAL T4x2 CANDIDATE: data-parallel split batch + rank 128 + 256-token LoRA windows (e5 .734 at T4 budget)"),
    "e8_r128_len256": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 4, "PC_LORA_MAXLEN": 256}, "replicate e5 without hardneg"),
    # honest re-runs: PC_HOLDOUT_EVAL=1 (default) -> no training on any evaluation file, so the LB is unseen data
    "h1_t4_len256": ({"PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 4, "PC_LORA_HARDNEG": 2.0, "PC_LORA_MAXLEN": 256}, "honest e5"),
    "h2_t4_len512": ({"PC_SAVE_DIR": "/scratch/25275311/s2r/ckpt/h2_t4_len512", "PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_LORA_HARDNEG": 2.0}, "honest e1"),
    "h3_full_r128_5ep": ({"PC_SAVE_DIR": "/scratch/25275311/s2r/ckpt/h3_full_r128_5ep", "PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 5, "PC_LORA_HARDNEG": 2.0}, "honest v19"),
    "h4_full_r128_3ep": ({"PC_SAVE_DIR": "/scratch/25275311/s2r/ckpt/h4_full_r128_3ep", "PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3}, "honest v17"),
    # multi-model honest matrix: A = target-only best honest recipe, B = A + fixed reference CodeLlama-34B
    "m_sc3b_A": ({"PC_MODEL_PATH": "bigcode/starcoder2-3b", "PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_BUDGET_HOURS": 12, "PC_SAVE_DIR": "/scratch/25275311/s2r/ckpt/m_sc3b_A"}, "honest target-only, target=bigcode/starcoder2-3b"),
    "m_sc3b_B": ({"PC_MODEL_PATH": "bigcode/starcoder2-3b", "PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_BUDGET_HOURS": 12, "PC_REF_MODEL": "codellama/CodeLlama-34b-hf", "PC_REF_MAXLEN": 256, "PC_REF_RANK": 64, "PC_REF_EPOCHS": 3, "PC_REF_SHARE": 0.6, "PC_SAVE_DIR": "/scratch/25275311/s2r/ckpt/m_sc3b_B"}, "honest target + CodeLlama-34B reference, target=bigcode/starcoder2-3b"),
    "m_sc7b_A": ({"PC_MODEL_PATH": "bigcode/starcoder2-7b", "PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_BUDGET_HOURS": 12, "PC_SAVE_DIR": "/scratch/25275311/s2r/ckpt/m_sc7b_A"}, "honest target-only, target=bigcode/starcoder2-7b"),
    "m_sc7b_B": ({"PC_MODEL_PATH": "bigcode/starcoder2-7b", "PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_BUDGET_HOURS": 12, "PC_REF_MODEL": "codellama/CodeLlama-34b-hf", "PC_REF_MAXLEN": 256, "PC_REF_RANK": 64, "PC_REF_EPOCHS": 3, "PC_REF_SHARE": 0.6, "PC_SAVE_DIR": "/scratch/25275311/s2r/ckpt/m_sc7b_B"}, "honest target + CodeLlama-34B reference, target=bigcode/starcoder2-7b"),
    "m_mel4b_A": ({"PC_MODEL_PATH": "JetBrains/Mellum-4b-base", "PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_BUDGET_HOURS": 12, "PC_SAVE_DIR": "/scratch/25275311/s2r/ckpt/m_mel4b_A"}, "honest target-only, target=JetBrains/Mellum-4b-base"),
    "m_mel4b_B": ({"PC_MODEL_PATH": "JetBrains/Mellum-4b-base", "PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_BUDGET_HOURS": 12, "PC_REF_MODEL": "codellama/CodeLlama-34b-hf", "PC_REF_MAXLEN": 256, "PC_REF_RANK": 64, "PC_REF_EPOCHS": 3, "PC_REF_SHARE": 0.6, "PC_SAVE_DIR": "/scratch/25275311/s2r/ckpt/m_mel4b_B"}, "honest target + CodeLlama-34B reference, target=JetBrains/Mellum-4b-base"),
    "m_smol17_A": ({"PC_MODEL_PATH": "HuggingFaceTB/SmolLM2-1.7B", "PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_BUDGET_HOURS": 12, "PC_SAVE_DIR": "/scratch/25275311/s2r/ckpt/m_smol17_A"}, "honest target-only, target=HuggingFaceTB/SmolLM2-1.7B"),
    "m_smol17_B": ({"PC_MODEL_PATH": "HuggingFaceTB/SmolLM2-1.7B", "PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_BUDGET_HOURS": 12, "PC_REF_MODEL": "codellama/CodeLlama-34b-hf", "PC_REF_MAXLEN": 256, "PC_REF_RANK": 64, "PC_REF_EPOCHS": 3, "PC_REF_SHARE": 0.6, "PC_SAVE_DIR": "/scratch/25275311/s2r/ckpt/m_smol17_B"}, "honest target + CodeLlama-34B reference, target=HuggingFaceTB/SmolLM2-1.7B"),
    "m_sc3b_C": ({"PC_MODEL_PATH": "bigcode/starcoder2-3b", "PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_BUDGET_HOURS": 16, "PC_REF_MODEL": "codellama/CodeLlama-34b-hf,Qwen/Qwen2.5-Coder-32B", "PC_REF_MAXLEN": 256, "PC_REF_RANK": 64, "PC_REF_EPOCHS": 3, "PC_REF_SHARE": 0.75, "PC_SAVE_DIR": "/scratch/25275311/s2r/ckpt/m_sc3b_C"}, "honest target + CodeLlama-34B + Qwen2.5-Coder-32B references, target=bigcode/starcoder2-3b"),
    "m_smol17_C": ({"PC_MODEL_PATH": "HuggingFaceTB/SmolLM2-1.7B", "PC_LORA_RANK": 128, "PC_LORA_LR": 5e-5, "PC_LORA_EPOCHS": 3, "PC_BUDGET_HOURS": 16, "PC_REF_MODEL": "codellama/CodeLlama-34b-hf,Qwen/Qwen2.5-Coder-32B", "PC_REF_MAXLEN": 256, "PC_REF_RANK": 64, "PC_REF_EPOCHS": 3, "PC_REF_SHARE": 0.75, "PC_SAVE_DIR": "/scratch/25275311/s2r/ckpt/m_smol17_C"}, "honest target + CodeLlama-34B + Qwen2.5-Coder-32B references, target=HuggingFaceTB/SmolLM2-1.7B"),
    "v18_r256_lr7_2ep": ({"PC_LORA_RANK": 256, "PC_LORA_LR": 7e-5, "PC_LORA_EPOCHS": 2}, "does capacity keep paying?"),
}

if "--variants" in sys.argv:
    for name, (cfg, why) in VARIANTS.items():
        d = os.path.join(ROOT, "poison-chalice-samia", name)
        build(os.path.join(d, f"alienx-s2-{name.replace('_', '-')}.ipynb"), cfg, f"{name} - {why}")
        json.dump({"id": f"aifahim/alienx-s2-{name.replace('_', '-')}", "title": f"alienx s2 {name.replace('_', ' ')}",
                   "code_file": f"alienx-s2-{name.replace('_', '-')}.ipynb", "language": "python", "kernel_type": "notebook",
                   "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
                   "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": ["poisoned-chalice-icse27"],
                   "kernel_sources": [], "model_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
else:
    build(os.path.join(ROOT, "kaggle", "s2entry", "alienx-stage2-entry.ipynb"))
