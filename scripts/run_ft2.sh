#!/bin/bash
# Extract activations from the fine-tuned (ckpt-2500) StarCoder2-15b backbone,
# for validation.csv (5k) and the FULL train.csv (49,040) in 4 chunks, then probe.
set -u
cd /home/people/25275311/mia
source ~/mia_env/bin/activate
export HF_HOME=/scratch/25275311/hf
ADAPTER=${ADAPTER:-/scratch/25275311/ft_out/checkpoint-2500}
S=/scratch/25275311
echo "=== ADAPTER=$ADAPTER  $(date) ===" 

R() {  # R <name> <extra args...>
  local name=$1; shift
  srun --partition=csgpu --gres=gpu:1 --time=08:00:00 --job-name=$name \
    python src/extract_ft.py --adapter "$ADAPTER" "$@" > ~/mia/ft2_$name.log 2>&1
  echo "$name exit=$? $(date)"
}

R val   --csv data/validation.csv --out $S/ftact2_val.npy &
R t0    --csv data/train.csv --start 0     --end 12260 --out $S/ftact2_train_0.npy &
R t1    --csv data/train.csv --start 12260 --end 24520 --out $S/ftact2_train_1.npy &
R t2    --csv data/train.csv --start 24520 --end 36780 --out $S/ftact2_train_2.npy &
R t3    --csv data/train.csv --start 36780 --end 49040 --out $S/ftact2_train_3.npy &
wait
echo "=== EXTRACT ALL DONE $(date) ==="
ls -la $S/ftact2_*.npy
srun --partition=csgpu --gres=gpu:1 --time=02:00:00 --job-name=ft2probe \
  python src/train_ft_probe2.py > ~/mia/ft2probe.log 2>&1
echo "probe exit=$? $(date)"
tail -20 ~/mia/ft2probe.log
echo "FT2_CHAIN_DONE"
