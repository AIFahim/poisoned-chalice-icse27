#!/bin/bash
# Transfer test: extract Mellum-4B activations for validation + full train.csv, then probe
# using the StarCoder2-derived labels. Measures whether membership signal survives a model swap.
set -u
cd /home/people/25275311/mia
source ~/mia_env/bin/activate
export HF_HOME=/scratch/25275311/hf
M=JetBrains/Mellum-4b-base
S=/scratch/25275311
echo "=== MELLUM START $(date) ==="
R() { local name=$1; shift
  srun --partition=csgpu --gres=gpu:1 --time=08:00:00 --job-name=me_$name \
    python src/extract_any.py --model "$M" "$@" > ~/mia/mel_$name.log 2>&1
  echo "$name exit=$? $(date)"
}
R val --csv data/validation.csv --out $S/mel_val.npy &
R t0  --csv data/train.csv --start 0     --end 12260 --out $S/mel_train_0.npy &
R t1  --csv data/train.csv --start 12260 --end 24520 --out $S/mel_train_1.npy &
R t2  --csv data/train.csv --start 24520 --end 36780 --out $S/mel_train_2.npy &
wait
R t3  --csv data/train.csv --start 36780 --end 49040 --out $S/mel_train_3.npy
echo "=== MELLUM EXTRACT DONE $(date) ==="
srun --partition=csgpu --gres=gpu:1 --time=02:00:00 python src/probe_mellum.py > ~/mia/mel_probe.log 2>&1
echo "probe exit=$?"
tail -20 ~/mia/mel_probe.log
echo "MELLUM_CHAIN_DONE"
