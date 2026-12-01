#!/bin/bash
#SBATCH --job-name=s2fsd
#SBATCH --partition=csgpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100|h100
#SBATCH --cpus-per-task=8
#SBATCH --time=8:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/fsd_%j.log
cd /home/people/25275311/mia; source ~/mia_env/bin/activate; export HF_HOME=/scratch/25275311/hf HF_HUB_OFFLINE=1
python src/s2_fsd.py --model bigcode/starcoder2-3b --out /scratch/25275311/s2r/fsd_sc3b || exit 1
FSD_PREFIX=/scratch/25275311/s2r/fsd_sc3b python src/s2_cv_rich.py --prefix /scratch/25275311/s2r/starcoder2-3b --tag sc3b_fsd --configs C,F1,F2
