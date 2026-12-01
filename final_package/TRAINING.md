# How the shipped artifacts were produced

The competition requires the scripts that trained any pre-built artifact to be included. They are in `src/`.
They are not run during Stage 2 (only `run.sh` / `src/s2x_stage2.py` is). Everything below was trained only on
`data/train.csv` (the provided training data) on top of public base models; no validation row was trained on.

## 1. The five reference adapters (`alienx_s2pkg/adapters/*.pt`)

Common recipe (stored in every adapter's `config`): LoRA classifier on the first half of the decoder layers
(depth 0.5), LoRA rank 64 on every linear layer, alpha = 2 x rank, dropout 0.05; masked mean of the last kept
hidden state -> LayerNorm -> linear head; binary cross-entropy; first 512 tokens of each file; 16 files per
update, AdamW, learning rate 5e-5 (10x for the head), 50 warm-up steps then linear decay to 5%, gradient
clipping 1.0, bf16, gradient checkpointing; 3 epochs = 8,913 updates over the 47,522 training rows. The 1,518
rows with `int(md5(sample_id), 16) % 33 == 0` are never trained on; the checkpoint with the best AUC on them
is kept.

| adapter | public base model | script | selection AUC | best update | training time |
|---|---|---|---|---|---|
| `cl34.pt` | `codellama/CodeLlama-34b-hf` | `s2_ref_pretrain.py` | 0.9217 | 6,000 | 16.2 h |
| `qw32.pt` | `Qwen/Qwen2.5-Coder-32B` | `s2_ref_pretrain.py` | 0.9248 | 5,942 | 16.0 h |
| `qw14.pt` | `Qwen/Qwen2.5-Coder-14B` | `s2x_ref.py` | 0.9219 | 5,942 | 7.3 h |
| `ds33.pt` | `deepseek-ai/deepseek-coder-33b-base` | `s2x_ref.py` | 0.9240 | 6,000 | 16.5 h |
| `ds67.pt` | `deepseek-ai/deepseek-coder-6.7b-base` | `s2x_ref.py` | 0.9139 | 8,000 | 3.6 h |

Commands (one GPU each, A100/H100 80 GB; `MODELS` = a folder with the downloaded public models; the defaults of
both scripts are the recipe above):

```bash
python src/s2_ref_pretrain.py --model $MODELS/CodeLlama-34b-hf   --train data/train.csv --out adapters_raw/cl34.pt
python src/s2_ref_pretrain.py --model $MODELS/Qwen2.5-Coder-32B  --train data/train.csv --out adapters_raw/qw32.pt
python src/s2x_ref.py --model $MODELS/Qwen2.5-Coder-14B          --name qw14 --data data --out adapters_raw
python src/s2x_ref.py --model $MODELS/deepseek-coder-33b-base    --name ds33 --data data --out adapters_raw
python src/s2x_ref.py --model $MODELS/deepseek-coder-6.7b-base   --name ds67 --data data --out adapters_raw
```

`s2x_ref.py` additionally scores `data/validation.csv` with the trained adapter (`<name>_val.npy`), which is how
the validation numbers in the report were measured; it never trains on validation rows.

## 2. The trimmed helper models (`alienx_s2pkg/models/*`)

The adapters only use the first half of each model's layers, so the package stores only those layers (the
public weights, unchanged, cut to `num_hidden_layers = k`), which halves disk and memory. Scores are unchanged
(rank correlation 1.0000 with the full models on the 5,000 validation files).

```bash
python src/s2x_trim.py --pkg alienx_s2pkg \
  --helper cl34=adapters_raw/cl34.pt --helper qw32=adapters_raw/qw32.pt \
  --helper qw14=adapters_raw/qw14.pt --helper ds33=adapters_raw/ds33.pt --helper ds67=adapters_raw/ds67.pt
```

This writes `alienx_s2pkg/models/<name>/` (safetensors + tokenizer) and `alienx_s2pkg/adapters/<name>.pt` (the
same LoRA and head weights, config `depth=1.0` because the model is already cut).

## 3. What is trained during the Stage 2 run

The classifier on the held-out target model is trained inside `src/s2x_stage2.py` with the same recipe (rank 128),
on `data/train.csv`, because it depends on the target model. Nothing else is trained at run time.
