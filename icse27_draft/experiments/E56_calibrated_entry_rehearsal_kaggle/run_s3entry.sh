#!/bin/bash
# Full Stage-2 rehearsal of src/s3_entry.py, offline, fresh process, as the organisers will run it.
# usage: sbatch -J s3e_<name> --constraint=... run_s3entry.sh <target hf repo dir name> <name>
#SBATCH --partition=csgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/s3e_%x_%j.log
cd /home/people/25275311/mia; source ~/mia_env/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HOME=/tmp/empty_hf_home
export MODEL_PATH=$(ls -d /scratch/25275311/hf/hub/models--$1/snapshots/*/ | head -1)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
O=/scratch/25275311/s3run/$2; mkdir -p $O
python src/s3_entry.py --manifest data/validation.csv --train data/train.csv --pkg /scratch/25275311/s3pkg --out $O/submission.csv
echo "exit=$?"
