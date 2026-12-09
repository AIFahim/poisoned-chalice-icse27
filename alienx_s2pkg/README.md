# alienx_s2pkg: model weights (not included in this repository)

**Stage-2 evaluation:** these files are in `alienx_final_package.zip` on Google Drive; see "Assembling the
package" in `../README.md` for where to put them.

This folder holds the model files that `run.sh` loads. We put the adapters and models here, and they will
not be public until the paper is accepted. Until then, `adapters/` and `models/` are empty.

When released, the layout is:

| path | contents | size |
|---|---|---|
| `adapters/{cl34,qw32,qw14,ds33,ds67}.pt` | LoRA + classification-head weights, trained on `train.csv` only | 3.6 GB |
| `models/cl34/` | CodeLlama-34B (`codellama/CodeLlama-34b-hf`), cut to the decoder layers the adapter uses | |
| `models/qw32/` | Qwen2.5-Coder-32B (`Qwen/Qwen2.5-Coder-32B`), cut the same way | |
| `models/qw14/` | Qwen2.5-Coder-14B (`Qwen/Qwen2.5-Coder-14B`), cut the same way | |
| `models/ds33/` | DeepSeek-Coder-33B (`deepseek-ai/deepseek-coder-33b-base`), cut the same way | |
| `models/ds67/` | DeepSeek-Coder-6.7B (`deepseek-ai/deepseek-coder-6.7b-base`), cut the same way | |

The five models together are about 118 GB. `../SHA256SUMS` lists the checksum of every file that goes here,
so a copy can be checked with `sha256sum -c SHA256SUMS` from the package root. `../TRAINING.md` describes how
each file was produced, and `../MODEL_LICENSES.md` gives the licence of each base model.
