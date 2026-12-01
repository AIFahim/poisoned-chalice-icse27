#!/bin/bash
# Target-only hidden-state probe (src/s4_probe.py). usage: sbatch -J <name> run_probe.sh <s4_probe args>
#SBATCH --partition=csgpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100|h100
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/probe_%x_%j.log
cd /home/people/25275311/mia; source ~/mia_env/bin/activate
python src/s4_probe.py "$@"
echo "exit=$?"
