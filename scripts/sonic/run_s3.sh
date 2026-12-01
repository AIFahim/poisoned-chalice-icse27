#!/bin/bash
#SBATCH --partition=dev
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/s3_%x_%j.log
cd /home/people/25275311/mia; source ~/mia_env/bin/activate
F=/scratch/25275311/s2r; A=/home/people/25275311/mia/scores_attacks_full.csv
python src/s3_ref2.py $F data $A /scratch/25275311/s3ref
echo "exit=$?"
