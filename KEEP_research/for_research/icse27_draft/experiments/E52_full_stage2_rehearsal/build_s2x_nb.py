"""Build the main Stage-2 notebook (src/s2x_stage2.py and the modules it uses, inlined) -> stage2_submission.ipynb.

This is the 0.747 entry: a LoRA classifier trained on the target at run time, fused with five shipped
helper models (trimmed to the layers their adapters use, package built by src/s2x_trim.py). The organisers
run the notebook offline on one A100 80GB, so every module is pasted into its own cell and the entry's
argparse reads the configuration cell through sys.argv. Writes the repo root and final_notebook_alt_docs/. Usage:
    python kaggle/build_s2x_nb.py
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


ent_src = open(os.path.join(ROOT, "src", "s2x_stage2.py")).read()
doc = ent_src[3:ent_src.index('"""', 3)].strip()

md = ("# AlienX - Stage 2 entry: target-model LoRA classifier fused with five helper models\n\n" + doc + """

**How to run:** set `MODEL_PATH` (the target model directory) and the paths in the configuration cell, then
run all cells. Internet is not needed. Output: `submission.csv` with `sample_id,membership_score`.
Resources measured in our rehearsal (Sonic cluster): about 4.5 h in total, peak GPU 37-65 GB, peak RAM
12 GB, package 121 GB on disk; all within the 1x A100 80GB / 128 GB RAM / 200 GB / 24 h job.

**Package (`PKG`, 121 GB):** `models/<name>/` are the public base models cut to the decoder layers our
adapters use (CodeLlama-34B, Qwen2.5-Coder-32B, Qwen2.5-Coder-14B, DeepSeek-Coder-33B, DeepSeek-Coder-6.7B),
and `adapters/<name>.pt` the LoRA + head weights trained on train.csv. Rebuildable from the public
models with src/s2x_trim.py.

Full documentation and all measured scores: `final_notebook_docs/`.
""")

config = '''# --- configuration: the only cell to edit
import os, sys
MODEL_PATH = os.environ.get("MODEL_PATH", "/path/to/target_model")   # the held-out target model directory
MANIFEST = os.environ.get("PC_MANIFEST", "/data/test.csv")          # files to score (sample_id, content)
TRAIN = os.environ.get("PC_TRAIN", "/data/train.csv")               # Stage 1 train.csv (target LoRA training)
PKG = os.environ.get("PC_PKG", "/data/alienx_s2pkg")                # models/ + adapters/ (see above)
OUT = os.environ.get("PC_OUT", "submission.csv")
sys.argv = ["s2x_stage2", "--target", MODEL_PATH, "--manifest", MANIFEST, "--train", TRAIN,
            "--pkg", PKG, "--out", OUT]'''

code = [(None, config),
        ("tokenizer / model loading (src/s2_extract.py)", body("s2_extract.py")),
        ("runtime LoRA classifier (src/s2_lora.py)", body("s2_lora.py")),
        ("entry (src/s2x_stage2.py)", body("s2x_stage2.py"))]
cells = [{"cell_type": "markdown", "metadata": {}, "source": md}]
for t, src in code:
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": (f"# --- {t}\n" if t else "") + src})
compile("\n".join(c["source"] for c in cells[1:]), "notebook", "exec")
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for out in (os.path.join(ROOT, "stage2_submission.ipynb"), os.path.join(ROOT, "final_notebook_alt_docs", "stage2_submission.ipynb")):
    json.dump(nb, open(out, "w"), indent=1); print("wrote", out)
