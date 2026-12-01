#!/bin/bash
#SBATCH --job-name=s2rich
#SBATCH --partition=csgpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100|h100
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/rich_%j.log
cd /home/people/25275311/mia; source ~/mia_env/bin/activate; export HF_HOME=/scratch/25275311/hf HF_HUB_OFFLINE=1
python src/s2_feat_rich.py --model bigcode/starcoder2-3b --csv data/train.csv data/validation.csv --out /scratch/25275311/s2r/rich_sc3b || exit 1
RICH_PREFIX=/scratch/25275311/s2r/rich_sc3b python src/s2_cv_rich.py --prefix /scratch/25275311/s2r/starcoder2-3b --tag sc3b_rich --configs C,E,R1,R2,R3,R4,R5
