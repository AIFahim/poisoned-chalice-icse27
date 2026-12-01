#!/bin/bash
#SBATCH --job-name=s2fsdcv
#SBATCH --partition=csgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=3:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/fsdcv_%j.log
cd /home/people/25275311/mia; source ~/mia_env/bin/activate
FSD_PREFIX=/scratch/25275311/s2r/fsd_sc3b python src/s2_cv_rich.py --prefix /scratch/25275311/s2r/starcoder2-3b --tag sc3b_fsd --configs C,F1,F2
