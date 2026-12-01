# E33 - Context length 512 vs 2,048 vs 4,096 on the Qwen fine-tune

Full write-up: `icse27_draft/experiments.md`, section **E33**.

Files in this folder are copies; the original path is listed. Model weights, adapters and large
feature files are not copied - see the 'Weights / artifacts' paragraph in experiments.md.

| file | copied from |
|---|---|
| `cmp_4k.py` | `models/sonic_mia_src/cmp_4k.py` |
| `cmp_ctx.py` | `models/sonic_mia_src/cmp_ctx.py` |
| `cmp_ctx_seeds.py` | `models/sonic_mia_src/cmp_ctx_seeds.py` |
| `finetune_qwen_long.py` | `models/sonic_mia_src/finetune_qwen_long.py` |
| `qwctx_probe.py` | `models/sonic_mia_src/qwctx_probe.py` |
| `sub_finetune_qwl2048.csv` | `models/submissions/sub_finetune_qwl2048.csv` |
| `sub_qwctx_pure.csv` | `models/submissions/sub_qwctx_pure.csv` |
| `trainer_state_qwl2048_ckpt3065.json` | `models/qwl2048_out/checkpoint-3065/trainer_state.json` |

