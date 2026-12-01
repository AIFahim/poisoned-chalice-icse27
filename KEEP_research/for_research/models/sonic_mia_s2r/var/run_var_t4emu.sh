#!/bin/bash
#SBATCH --job-name=s2var
#SBATCH --partition=csgpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100
#SBATCH --exclude=sonicgpu8
#SBATCH --cpus-per-task=8
#SBATCH --time=20:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/var/%x_%j.log
# Run one Stage 2 variant notebook exactly as Kaggle would (fresh namespace, no repo imports).
V=${V:?}; D=/home/people/25275311/mia/s2r/var/$V
mkdir -p $D/data; cd $D
ln -sf /home/people/25275311/mia/data/train.csv data/train.csv
ln -sf /home/people/25275311/mia/data/validation.csv data/validation.csv
ln -sf /home/people/25275311/mia/data/validation.csv validation.csv
source ~/mia_env/bin/activate
export PC_BUDGET_HOURS=2.4 HF_HOME=/scratch/25275311/hf HF_HUB_OFFLINE=1 PC_MODEL_PATH=${PC_MODEL_PATH:-bigcode/starcoder2-3b} PC_OUT=$D/sub_$V${TAGSFX}.csv
export PC_SAVE_DIR=${PC_SAVE_DIR:-/scratch/25275311/s2r/ckpt/$V}
unset PYTHONPATH
nvidia-smi --query-gpu=name --format=csv,noheader
# fail fast on nodes whose CUDA driver does not initialise (sonicgpu8 ran a whole job on CPU)
python -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 3)' || { echo "exit=3 no CUDA on $(hostname)"; exit 3; }
python /home/people/25275311/mia/s2r/devtest/run_nb.py $D/$V.ipynb
echo "exit=$?"
