#!/bin/bash
# Continuously mirror every training checkpoint from Sonic to the local repo as it is written.
# Full checkpoints (adapter + optimizer + scheduler + rng) so training can be resumed from any of
# them. Runs until the training job leaves the queue AND a final sync has completed.
cd /home/aifahim/dev/personal/poisoned_chalice_icse27
mkdir -p models/ft2
for i in $(seq 1 400); do
  rsync -a --partial sonic:/scratch/25275311/ft2_out/ models/ft2/ 2>/dev/null
  n=$(ls -d models/ft2/checkpoint-* 2>/dev/null | wc -l)
  running=$(ssh -o BatchMode=yes sonic 'squeue --me -h -o "%j" | grep -c ftlora2' 2>/dev/null || echo 1)
  echo "$(date +%H:%M) synced_checkpoints=$n training_running=$running"
  if [ "$running" = "0" ]; then
    rsync -a --partial sonic:/scratch/25275311/ft2_out/ models/ft2/ 2>/dev/null
    rsync -a --partial sonic:/scratch/25275311/ft2_adapter models/ft2/ 2>/dev/null
    echo "FINAL SYNC DONE, checkpoints=$(ls -d models/ft2/checkpoint-* 2>/dev/null | wc -l)"
    exit 0
  fi
  sleep 600
done
echo "SYNC LOOP ENDED (max iterations)"
