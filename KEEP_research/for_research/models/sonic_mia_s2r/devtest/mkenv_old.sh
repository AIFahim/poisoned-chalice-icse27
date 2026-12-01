#!/bin/bash
#SBATCH --partition=csgpu
#SBATCH --cpus-per-task=4
#SBATCH --time=1:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/devtest/mkenv_old_%j.log
source ~/mia_env/bin/activate
rm -rf /scratch/25275311/tf448_overlay
pip install -q --no-deps --target /scratch/25275311/tf448_overlay "transformers==4.48.3" "tokenizers==0.21.0" "huggingface_hub==0.27.1" "safetensors>=0.4" 2>&1 | tail -2
PYTHONPATH=/scratch/25275311/tf448_overlay python -c "import torch,transformers,tokenizers;print(torch.__version__,transformers.__version__,tokenizers.__version__)"
echo exit=$?
