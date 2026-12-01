#!/bin/bash
# Bias breakdown of a Stage-2 submission: model-free shortcut scores (s2x_bias, once) then s3_bias.
#SBATCH --partition=dev
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=/home/people/25275311/mia/s2r/s3bias_%j.log
cd /home/people/25275311/mia; source ~/mia_env/bin/activate
X=/scratch/25275311/s2r/x; cp -n scores_attacks_full.csv $X/
[ -f $X/bias_scores.npy ] || python src/s2x_bias.py data $X > /dev/null
for f in "$@"; do echo "== $f"; python src/s3_bias.py $f data/validation.csv $X/scores_attacks_full.csv $X/bias_scores.npy; done
echo "exit=$?"
