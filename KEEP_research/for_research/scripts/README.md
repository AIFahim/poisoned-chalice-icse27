# Cluster orchestration scripts (Sonic)

Slurm job chains, run detached on the login node (`setsid nohup bash <script> > log 2>&1 &`).
They assume the Sonic layout: venv `~/mia_env`, data in `~/mia/data`, artifacts on
`/scratch/25275311`. Paths are hardcoded to account 25275311 — adjust for another account.

| script | what it does |
|---|---|
| `run_ft2.sh` | Extracts activations from the **fine-tuned** StarCoder2-15b (LoRA adapter) over `validation.csv` + all 49k of `train.csv`, split into 4 GPU jobs, then runs `train_ft_probe2.py`. Produced the `ft2` probe (val AUC 0.8943). |
| `run_mellum.sh` | Stage 2 transfer test: extracts **Mellum-4b-base** activations (shape-agnostic, via `extract_any.py`) over validation + 49k train, then `probe_mellum.py`. Produced val AUC 0.8501. |
| `wait_ft.sh` | Waits for the QLoRA fine-tune to emit `sub_finetune.csv`, then builds the classifier blends. |

**Note on GPU quota:** the partition allows ~4 GPUs per user (`QOSMaxGRESPerUser`); these scripts
launch 4 concurrent jobs and let Slurm queue the rest. `--mem` must NOT be passed on `csgpu` —
memory is not a tracked resource there and any `--mem` request fails with
"Requested node configuration is not available".
