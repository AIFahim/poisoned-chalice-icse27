"""Build the Kaggle notebook for the target-only attack (src/s5_worker.py + src/s5_main.py).

Cell 1 writes the per-GPU worker script to /tmp; cell 2 runs the main pipeline, which starts one worker per GPU.
Usage:  python kaggle/build_s5_nb.py [--smoke | --lora] && kaggle kernels push -p kaggle/<s5entry | s5smoke | s5lora>
"""
import json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = lambda n: open(os.path.join(ROOT, "src", n)).read()


def body(n):
    """module without docstring, __main__ block and cross-imports (they are inlined as earlier cells)"""
    s = src(n); s = s[s.index('"""', 3) + 3:]
    if '\nif __name__ == "__main__":' in s:
        s = s[:s.index('\nif __name__ == "__main__":')]
    return re.sub(r"^from s2_\w+ import .*\n", "", s, flags=re.M).strip("\n")

main = src("s5_main.py"); doc = main[3:main.index('"""', 3)].strip()
cells = [{"cell_type": "markdown", "metadata": {}, "source": "# AlienX - target-only membership attack\n\n" + doc},
         {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
          "source": "# --- per-GPU feature worker (src/s5_worker.py)\nopen('/tmp/s5_worker.py', 'w').write(" + repr(src("s5_worker.py")) + ")"},
         {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
          "source": "# --- model loading (src/s2_extract.py)\n" + body("s2_extract.py")},
         {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
          "source": "# --- LoRA classifier, single- and multi-GPU (src/s2_lora.py)\n" + body("s2_lora.py")},
         {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": "# --- main (src/s5_main.py)\n" + main}]
compile("\n".join(c["source"] for c in cells[1:]), "nb", "exec")
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
import sys
smoke = "--smoke" in sys.argv                     # small end-to-end check: 400 train + 300 validation files
if smoke:
    nb["cells"].insert(1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": "import os\nos.environ['S5_SMOKE'] = '1'\nos.environ['S5_NTRAIN'] = '400'"})
hours = sys.argv[sys.argv.index("--hours") + 1] if "--hours" in sys.argv else "8"      # LoRA wall-clock budget
lora = "--lora" in sys.argv                       # reuse the saved features of alienx-target-only + LoRA on the target
if lora:
    nb["cells"].insert(1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": "import os\nos.environ['S5_FEATURES'] = '1'\nos.environ['S5_LORA'] = '1'\nos.environ['S5_LORA_HOURS'] = '" + hours + "'"})
slug = "alienx-target-only" + ("-smoke" if smoke else "") + ("-lora" if lora else "") + ("-quick" if hours != "8" else "")
d = os.path.join(ROOT, "kaggle", "s5smoke" if smoke else ("s5lora" + ("quick" if hours != "8" else "") if lora else "s5entry"))
os.makedirs(d, exist_ok=True)
json.dump(nb, open(os.path.join(d, f"{slug}.ipynb"), "w"), indent=1)
json.dump({"id": f"aifahim/{slug}", "title": slug.replace("-", " "), "code_file": f"{slug}.ipynb",
           "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": [],
           "competition_sources": ["poisoned-chalice-icse27"],
           "kernel_sources": ["aifahim/alienx-target-only"] if lora else [], "model_sources": []},
          open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
print("wrote", d)
