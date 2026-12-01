#!/bin/bash
#SBATCH --job-name=s2smoke
#SBATCH --partition=csgpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100|h100
#SBATCH --time=01:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/smoke_%j.log
cd /home/people/25275311/mia; source ~/mia_env/bin/activate; export HF_HOME=/scratch/25275311/hf HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
for M in bigcode/starcoder2-3b JetBrains/Mellum-4b-base; do
  python src/s2_extract.py --model $M --csv s2r/smoke.csv --out /scratch/25275311/s2r/smoke_$(basename $M)
done
