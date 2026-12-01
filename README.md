# Poisoned Chalice (ICSE 2027): file-level membership inference on code language models

Team AlienX. Given a code file and white-box access to a language model, decide whether the model was trained
on that file. This repository holds the code, documentation, experiment log and paper of our solution. Data and
model weights are not in the repository (see "Data and weights").

## The solution

Standard membership attacks (loss, Min-K%, Min-K%++, zlib) are close to chance on this benchmark, so the entry
is built from **judges**: classifiers fine-tuned on the 49,040 labelled training files.

- **Target judge, trained during the run.** A LoRA classifier on the first half of the held-out target model's
  layers (rank 128, 3 epochs, best checkpoint on a fixed 3% hold-out), with a restart guard for runs that stall.
- **Five reference judges, trained beforehand.** The same recipe (rank 64) on five public code models:
  CodeLlama-34B, Qwen2.5-Coder-32B, Qwen2.5-Coder-14B, DeepSeek-Coder-33B, DeepSeek-Coder-6.7B. They are shipped
  cut to the layers their adapters use.
- **Fusion.** Each judge's scores are ranked within each language and the six ranks are averaged.

Results (honest: no component trained on the rows it is scored on):

| | score |
|---|---|
| competition score S on the 2,500 revealed validation rows | 0.747 (AUC 0.953) |
| public leaderboard, honest file | 0.728 |
| full run in the organisers' container (StarCoder2-3b as stand-in target) | S 0.746 on the revealed rows, leaderboard 0.719 |

The paper explains the method, the experiments behind each design choice and how the solution evolved.

## Repository layout

| path | what |
|---|---|
| `final_package/` | the Stage-2 replication package (code and documentation; its data and weights are shipped separately). `final_package/README.md` explains how to run it, the hardware and software it needs, and what it does |
| `icse27_draft/paper/`, `icse27_draft/paper_v4/` | the solution paper (LaTeX sources and PDF) |
| `icse27_draft/experiments.md` | log of all 71 experiments (E00-E70): why, how, results, what we learned |
| `icse27_draft/experiments/E*/` | per-experiment scripts and small result summaries |
| `final_notebook_alt_docs/` | documentation of the submitted solution: method, configuration, scores, rules, test results (`final_package_output.md`) |
| `final_notebook_docs/` | the target-only alternative (no reference models) |
| `stage2_container_test/` | how the package was tested in the official container (Slurm job, GPU memory cap, instructions) |
| `src/` | every script, Stage 1 and Stage 2 |
| `kaggle/` | notebook builders and the Kaggle notebooks we ran |
| `scripts/` | cluster job scripts |
| `docs/`, `reports/`, `research_notes/` | Stage-1 plan and results, literature review on membership inference for code models |
| `poison-chalice-samia/` | variant notebooks from the Stage-2 development |

Stage-1 history: `CHANGELOG.md`, `WRITEUP.md`, `HANDOFF_CONTEXT.md`, `notebooks/`.

## Running the Stage-2 package

See `final_package/README.md`. In short: put the package (code + weights) on a machine with one NVIDIA GPU of
48 GB or more (tested with the memory of an A100 80 GB), then run

```bash
MODEL_PATH=/path/to/target_model PC_MANIFEST=/path/to/test.csv bash run.sh /path/to/output
```

inside the official starter image (Docker or Apptainer) or a Python environment built from
`final_package/requirements.txt`. The output is `submission.csv` with `sample_id,membership_score`.

## Data and weights

Not stored in this repository:

- **Competition data** (`train.csv`, `validation.csv`): from the competition's Kaggle page or the Hugging Face
  dataset `Poisoned-Chalice/ICSE-2027-public`.
- **Base models**: public on Hugging Face (`codellama/CodeLlama-34b-hf`, `Qwen/Qwen2.5-Coder-32B`,
  `Qwen/Qwen2.5-Coder-14B`, `deepseek-ai/deepseek-coder-33b-base`, `deepseek-ai/deepseek-coder-6.7b-base`); their
  licences are in `final_package/MODEL_LICENSES.md` and `final_package/licenses/`.
- **Trained adapters and the trimmed models**: part of the replication package delivered to the organisers. They
  can be rebuilt from the public models and `train.csv` with the scripts and commands in
  `final_package/TRAINING.md`.
- **Score files, features, checkpoints and run logs** of the experiments: kept outside the repository; the numbers
  they produced are in `icse27_draft/experiments.md`.

## Team

Yusuf Iqbal Ifti, Samia Haque Tisha, Md Asif Iqbal Fahim (team AlienX).
