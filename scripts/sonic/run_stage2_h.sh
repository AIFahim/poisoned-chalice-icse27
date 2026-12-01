#!/bin/bash
#SBATCH --partition=csgpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/stage2h_%j.log
# Rehearsal of the organisers' run: 1x A100 80GB, 16 CPU, 128 GB RAM, 24 h, no internet.
cd /home/people/25275311/mia; source ~/mia_env/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HOME=/tmp/empty_hf_home
export MODEL_PATH=$(ls -d /scratch/25275311/hf/hub/models--bigcode--starcoder2-7b/snapshots/*/ | head -1)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | head -2
R=/scratch/25275311/s2r/stage2_run; mkdir -p $R
python -c "import pandas as pd; v=pd.read_csv('data/validation.csv'); v[['sample_id','content']].to_csv('$R/manifest.csv', index=False)"
python src/s2x_stage2.py --manifest $R/manifest.csv --train data/train.csv --pkg /scratch/25275311/s2pkg --out $R/submission.csv --reuse-target $R/target_scores_a100.npy 2>&1
echo "exit=$?"
