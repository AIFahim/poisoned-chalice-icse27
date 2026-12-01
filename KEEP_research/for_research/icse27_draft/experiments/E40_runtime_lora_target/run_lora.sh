#!/bin/bash
#SBATCH --job-name=s2lora
#SBATCH --partition=csgpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100|h100
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/lora_%j.log
cd /home/people/25275311/mia; source ~/mia_env/bin/activate; export HF_HOME=/scratch/25275311/hf HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name --format=csv,noheader
for M in ${MODELS:-JetBrains/Mellum-4b-base}; do
  T=$(basename $M); echo "=== S2 $T start $(date)"
  python src/s2_lora_rehearsal.py --model $M --out /scratch/25275311/s2r/lora_$T --budget-min ${BUDGET:-360} || echo "LORA_FAIL $T"
done
echo "=== LORA_CHAIN_DONE $(date)"
