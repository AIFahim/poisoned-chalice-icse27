#!/bin/bash
#SBATCH --partition=csgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=6:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/pkg_trim_%j.log
cd /home/people/25275311/mia; source ~/mia_env/bin/activate; export HF_HOME=/scratch/25275311/hf HF_HUB_OFFLINE=1
X=/scratch/25275311/s2r
python src/s2x_trim.py --pkg /scratch/25275311/s2pkg \
  --helper cl34=$X/refadapters/cl34_r64_l512_e3.pt --helper qw32=$X/refadapters/qw32_r64_l512_e3.pt \
  --helper qw14=$X/x/qw14_icse.pt --helper ds33=$X/x/ds33_icse.pt --helper ds67=$X/x/ds67_icse.pt
echo "exit=$?"; du -sh /scratch/25275311/s2pkg /scratch/25275311/s2pkg/models/*
