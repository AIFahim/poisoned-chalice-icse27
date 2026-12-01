#!/bin/bash
# Offline distillation labels (src/s4_teach.py): the 5 shipped helpers score an FSE-2026 pool. H100 (CodeLlama-34B).
#SBATCH --partition=csgpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/teach_%j.log
cd /home/people/25275311/mia; source ~/mia_env/bin/activate; export HF_HUB_OFFLINE=1
python src/s4_teach.py --pkg /scratch/25275311/s2pkg --fse /scratch/25275311/s2r/fse_clean.parquet --data data --n-per-lang 12000
echo "exit=$?"
