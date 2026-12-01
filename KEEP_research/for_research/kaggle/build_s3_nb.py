"""Build the self-contained Stage-2 notebook (src/s3_entry.py and the modules it uses, inlined).

The organisers run the notebook as-is, offline, so it cannot import from this repo: each module is
pasted into its own cell, the cross-module imports become aliases, and the entry's argparse reads the
configuration cell through sys.argv. Usage:
    python kaggle/build_s3_nb.py && kaggle kernels push -p kaggle/s3entry   # experimental target-only notebook + Kaggle T4 run
"""
import json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def body(name):
    s = open(os.path.join(ROOT, "src", name)).read()
    s = s[s.index('"""', 3) + 3:]                       # drop the module docstring
    if '\nif __name__ == "__main__":' in s:
        s = s[:s.index('\nif __name__ == "__main__":')]
    s = re.sub(r"^sys\.path\.insert\(.*\n", "", s, flags=re.M)
    s = re.sub(r"^from s2_\w+ import .*\n", "", s, flags=re.M)
    return s.strip("\n")


ent_src = open(os.path.join(ROOT, "src", "s3_entry.py")).read()
doc = ent_src[3:ent_src.index('"""', 3)].strip()
entry = "rich_run = run                                   # s2_feat_rich.run, inlined above\n" + body("s3_entry.py")

md = ("# AlienX - Stage 2 entry: calibrated membership attack on the target model\n\n" + doc + """

**How to run:** set `MODEL_PATH` (the target model directory) and the paths in the configuration cell, then
run all cells. Internet is not needed. Output: `submission.csv` with `sample_id,membership_score`.

**Package (`PKG`):** `refs/ds33/` and `refs/ds67/` hold the public deepseek-ai/deepseek-coder-33b-base and
deepseek-coder-6.7b-base weights; `ref_feats/` holds their signals on the 20k calibration sample, so only
the manifest is scored with them at run time. Set `REFS = "none"` to run on the target alone.

Full documentation and all measured scores: `final_notebook_docs/` in the team repository.
""")

config = '''# --- configuration: the only cell to edit
import os, sys
MODEL_PATH = os.environ.get("MODEL_PATH", "/path/to/target_model")   # the held-out target model directory
MANIFEST = os.environ.get("PC_MANIFEST", "/data/test.csv")          # files to score (sample_id, content)
TRAIN = os.environ.get("PC_TRAIN", "/data/train.csv")               # Stage 1 train.csv (labels used to calibrate)
PKG = os.environ.get("PC_PKG", "/data/alienx_pkg")                  # refs/ + ref_feats/ (see above)
REFS = os.environ.get("PC_REFS", "ds33,ds67")                       # or "none"
OUT = os.environ.get("PC_OUT", "submission.csv")
sys.argv = ["s3_entry", "--target", MODEL_PATH, "--manifest", MANIFEST, "--train", TRAIN,
            "--pkg", PKG, "--refs", REFS, "--out", OUT]'''

code = [(None, config),
        ("target attack signals (src/s2_extract.py)", body("s2_extract.py")),
        ("LoRA layers (src/s2_lora.py)", body("s2_lora.py")),
        ("FSD token statistics (src/s2_fsd.py)", body("s2_fsd.py")),
        ("loss-landscape signals (src/s2_feat_rich.py)", body("s2_feat_rich.py")),
        ("entry (src/s3_entry.py)", entry)]
kaggle_config = '''# --- configuration for the Kaggle T4 run (Stage-1 target StarCoder2-3b, public weights from Hugging Face)
# A Kaggle session is 12 h on T4s, which are ~4x slower than the organisers' A100 and cannot hold
# DeepSeek-33B, so this run reads 512 target tokens, calibrates on 8k train rows and uses DeepSeek-6.7B only.
import os, sys, glob
from huggingface_hub import snapshot_download
find = lambda pat: sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True))[0]
TRAIN, MANIFEST = find("train.csv"), find("validation.csv")
pat = ["*.json", "*.safetensors", "*.model", "*.txt", "tokenizer*"]
MODEL_PATH = snapshot_download("bigcode/starcoder2-3b", allow_patterns=pat, cache_dir="/tmp/hf")
PKG = "/tmp/pkg"; os.makedirs(f"{PKG}/refs", exist_ok=True)
if not os.path.exists(f"{PKG}/refs/ds67"):
    os.symlink(snapshot_download("deepseek-ai/deepseek-coder-6.7b-base", allow_patterns=pat, cache_dir="/tmp/hf"), f"{PKG}/refs/ds67")
if not os.path.exists(f"{PKG}/ref_feats"):
    os.symlink(os.path.dirname(find("ds67_cal_scalars.npy")), f"{PKG}/ref_feats")
sys.argv = ["s3_entry", "--target", MODEL_PATH, "--manifest", MANIFEST, "--train", TRAIN, "--pkg", PKG,
            "--refs", "ds67", "--n-cal", "8000", "--max-len", "512", "--ref-max-len", "1024",
            "--out", "/kaggle/working/submission.csv", "--work", "/tmp/work"]'''


def build(cfg, outs):
    cells = [{"cell_type": "markdown", "metadata": {}, "source": md}]
    for t, src in [(None, cfg)] + code[1:]:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": (f"# --- {t}\n" if t else "") + src})
    compile("\n".join(c["source"] for c in cells[1:]), "notebook", "exec")
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for out in outs:
        os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(nb, open(out, "w"), indent=1); print("wrote", out)


build(config, [os.path.join(ROOT, "kaggle", "s3entry", "stage2_target_only.ipynb")])
build(kaggle_config, [os.path.join(ROOT, "kaggle", "s3entry", "alienx-stage2-final.ipynb")])
json.dump({"id": "aifahim/alienx-stage2-final", "title": "alienx stage2 final", "code_file": "alienx-stage2-final.ipynb",
           "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["aifahim/alienx-s3-reffeats"],
           "competition_sources": ["poisoned-chalice-icse27"], "kernel_sources": [], "model_sources": []},
          open(os.path.join(ROOT, "kaggle", "s3entry", "kernel-metadata.json"), "w"), indent=1)
