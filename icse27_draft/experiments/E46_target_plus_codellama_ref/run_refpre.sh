#!/bin/bash
#SBATCH --partition=csgpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100
#SBATCH --exclude=sonicgpu8
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/refpre_%x_%j.log
cd /home/people/25275311/mia; source ~/mia_env/bin/activate; export HF_HOME=/scratch/25275311/hf HF_HUB_OFFLINE=1
python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 3)" || { echo "exit=3 no CUDA"; exit 3; }
python src/s2_ref_pretrain.py --model $M --out /scratch/25275311/s2r/refadapters/$N.pt --rank ${R:-64} --max-len ${L:-512} --epochs ${E:-3} --budget-h ${BH:-20}
echo "exit=$?"
