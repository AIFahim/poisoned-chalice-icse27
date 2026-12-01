#!/bin/bash
#SBATCH --job-name=s2dev
#SBATCH --partition=csgpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100|h100
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/devtest/dev_%j.log
cd /home/people/25275311/mia/s2r/devtest; source ~/mia_env/bin/activate
export HF_HOME=/scratch/25275311/hf HF_HUB_OFFLINE=1 PC_MODEL_PATH=${M:-bigcode/starcoder2-3b} PC_OUT=sub_dev.csv PYTHONPATH=/home/people/25275311/mia/src
unset PYTHONPATH; export PC_BUDGET_HOURS=0.5 PC_LORA_MIN_S=300 PC_LORA_RESERVE_S=120; python run_nb.py alienx-stage2-entry.ipynb
echo "exit=$?"
