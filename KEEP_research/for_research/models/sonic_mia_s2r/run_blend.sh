#!/bin/bash
#SBATCH --job-name=s2blend
#SBATCH --partition=csgpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100|h100
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/blend_%j.log
cd /home/people/25275311/mia; source ~/mia_env/bin/activate
python src/s2_blend.py /scratch/25275311/s2r/${T:-Mellum-4b-base} /scratch/25275311/s2r/lora_${T:-Mellum-4b-base}.npy
