#!/bin/bash
#SBATCH --partition=csgpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100
#SBATCH --exclude=sonicgpu8
#SBATCH --cpus-per-task=8
#SBATCH --time=1:30:00
#SBATCH --output=/home/people/25275311/mia/s2r/devtest/compat_%j.log
cd /home/people/25275311/mia/s2r/devtest; source ~/mia_env/bin/activate; export PYTHONPATH=/scratch/25275311/tf448_overlay
python -c "import transformers; print(\"transformers\", transformers.__version__)"
export HF_HOME=/scratch/25275311/hf HF_HUB_OFFLINE=1 PC_MODEL_PATH=bigcode/starcoder2-3b PC_REF_MODEL=deepseek-ai/deepseek-coder-6.7b-base PC_REF_MAXLEN=256 PC_OUT=sub_compat.csv PC_BUDGET_HOURS=0.7 PC_LORA_MIN_S=300 PC_LORA_RESERVE_S=200
python run_nb.py compat.ipynb; echo exit=$?
