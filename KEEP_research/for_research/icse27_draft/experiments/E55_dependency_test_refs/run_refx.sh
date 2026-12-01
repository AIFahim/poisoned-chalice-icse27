#!/bin/bash
# Frozen reference-model attack signals (s2_extract scalars) on a 20k train subset + validation.
# usage: sbatch -J refx_<name> [--constraint=...] run_refx.sh <hf repo dir name> <name>
#SBATCH --partition=csgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/refx_%x_%j.log
cd /home/people/25275311/mia; source ~/mia_env/bin/activate; export HF_HUB_OFFLINE=1
M=$(ls -d /scratch/25275311/hf/hub/models--$1/snapshots/*/ | head -1)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ -f data/train_s20k.csv ] || python -c "
import pandas as pd; t=pd.read_csv('data/train.csv'); t.sample(n=20000, random_state=0).to_csv('data/train_s20k.csv', index=False)"
mkdir -p /scratch/25275311/s3ref
python src/s2_extract.py --model "$M" --csv data/train_s20k.csv data/validation.csv --out /scratch/25275311/s3ref/$2 --max-len 1024
echo "exit=$?"
