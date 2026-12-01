#!/bin/bash
#SBATCH --job-name=s2reh
#SBATCH --partition=csgpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100|h100
#SBATCH --cpus-per-task=8
#SBATCH --time=48:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/reh_%j.log
# Leave-one-model-out Stage 2 rehearsal: extract (train+val) per stand-in target, then score recipes.
cd /home/people/25275311/mia; source ~/mia_env/bin/activate; export HF_HOME=/scratch/25275311/hf HF_HUB_OFFLINE=1
O=/scratch/25275311/s2r
for M in ${MODELS:-bigcode/starcoder2-3b JetBrains/Mellum-4b-base HuggingFaceTB/SmolLM2-1.7B HuggingFaceTB/SmolLM3-3B-Base bigcode/starcoder2-7b}; do
  T=$(basename $M)
  echo "=== $T extract start $(date)"
  if [ ! -f $O/${T}_validation_scalars.npy ]; then
    python src/s2_extract.py --model $M --csv data/train.csv data/validation.csv --out $O/$T || { echo "EXTRACT_FAIL $T"; continue; }
  fi
  echo "=== $T rehearsal start $(date)"
  python src/s2_rehearsal.py --prefix $O/$T --tag $T --out s2r/res_${T}.json || echo "REH_FAIL $T"
done
echo "=== CHAIN_DONE $(date)"
