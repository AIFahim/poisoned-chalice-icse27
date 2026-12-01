# Licences of the redistributed model weights

`alienx_s2pkg/models/` contains copies of five public models. Each copy is **modified**: only the first half of
the model's decoder layers is kept (with the embeddings, final norm and output layer), as described in
`TRAINING.md`. No other change was made to the weights. The adapters in `alienx_s2pkg/adapters/` were trained by
us on the competition's `train.csv`.

Each model is distributed under its own licence; the full texts are in `licenses/`, copied from the models'
official Hugging Face pages on 2026-11-30.

| folder | original model | licence | full text |
|---|---|---|---|
| `models/cl34` | [codellama/CodeLlama-34b-hf](https://huggingface.co/codellama/CodeLlama-34b-hf) | Llama 2 Community License Agreement, with the Llama Code Acceptable Use Policy | `licenses/CodeLlama-34B_LICENSE.txt`, `licenses/CodeLlama-34B_USE_POLICY.md` |
| `models/qw32` | [Qwen/Qwen2.5-Coder-32B](https://huggingface.co/Qwen/Qwen2.5-Coder-32B) | Apache License 2.0 | `licenses/Qwen2.5-Coder-32B_LICENSE.txt` |
| `models/qw14` | [Qwen/Qwen2.5-Coder-14B](https://huggingface.co/Qwen/Qwen2.5-Coder-14B) | Apache License 2.0 | `licenses/Qwen2.5-Coder-14B_LICENSE.txt` |
| `models/ds33` | [deepseek-ai/deepseek-coder-33b-base](https://huggingface.co/deepseek-ai/deepseek-coder-33b-base) | DeepSeek License Agreement, version 1.0 (including its use restrictions, Attachment A) | `licenses/DeepSeek-Coder-33B_LICENSE.txt` |
| `models/ds67` | [deepseek-ai/deepseek-coder-6.7b-base](https://huggingface.co/deepseek-ai/deepseek-coder-6.7b-base) | DeepSeek License Agreement, version 1.0 (including its use restrictions, Attachment A) | `licenses/DeepSeek-Coder-6.7B_LICENSE.txt` |

**Notice required by the Llama 2 licence:** Llama 2 is licensed under the LLAMA 2 Community License, Copyright (c)
Meta Platforms, Inc. All Rights Reserved.

Use of these weights is subject to the respective licences and use policies. They are included only so that the
package runs offline; the same weights can be rebuilt from the public models with `src/s2x_trim.py`
(`TRAINING.md`, section 2).
