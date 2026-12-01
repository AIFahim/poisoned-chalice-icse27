#!/bin/bash
# Wait for the QLoRA fine-tune to write sub_finetune.csv, then build the classifier blends.
cd /home/people/25275311/mia
source ~/mia_env/bin/activate
for i in $(seq 1 240); do
  if [ -f ~/mia/sub_finetune.csv ]; then
    echo "sub_finetune.csv appeared $(date)"
    sleep 10
    python src/blend_ft_clf.py
    echo "CLF_CHAIN_DONE"
    exit 0
  fi
  sleep 60
done
echo "CLF_CHAIN_TIMEOUT"
