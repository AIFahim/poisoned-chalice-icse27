# Main solution, explained step by step (honest S 0.747)

Notebook: `stage2_submission.ipynb`. It is built automatically by `kaggle/build_s2x_nb.py` from three source
files: `src/s2_extract.py` (loading), `src/s2_lora.py` (the classifier), `src/s2x_stage2.py` (the run itself).
This page walks through what happens, cell by cell, in plain words.

---

## 1. The idea in one paragraph

We have to give every code file a score: high = "this file was in the target model's training data"
(member), low = "it was not" (non-member). We build **six judges** and **average their opinions**:

- **1 judge built from the target model** (the model the organisers give us). It is trained *during the run*,
  because we do not know the target in advance.
- **5 judges built from big public code models** (CodeLlama-34B, Qwen2.5-Coder-32B, Qwen2.5-Coder-14B,
  DeepSeek-Coder-33B, DeepSeek-Coder-6.7B). They were trained *before* the run, on our own GPUs, and we ship
  them in a package. We call them **helpers**.

Every judge is the same kind of thing: a language model that reads the first 512 tokens of a file plus a
small trained "head" that turns what it read into one number. Averaging six different judges is much more
reliable than any single one: each alone scores 0.61-0.66, together 0.747.

```
                       +-----------------------------+
   files to score ---> | judge 1: TARGET (trained    | ---> score_1 --+
   (manifest)          |          during the run)    |                |
                       +-----------------------------+                |
                       | judge 2: CodeLlama-34B      | ---> score_2 --+
                       | judge 3: Qwen2.5-Coder-32B  | ---> score_3 --+---> rank per language
                       | judge 4: Qwen2.5-Coder-14B  | ---> score_4 --+     and average ---> submission.csv
                       | judge 5: DeepSeek-Coder-33B | ---> score_5 --+
                       | judge 6: DeepSeek-Coder-6.7B| ---> score_6 --+
                       +-----------------------------+
                         judges 2-6 = shipped package (trained before the run)
```

---

## 2. What a "judge" is (the classifier inside every judge)

Think of a language model as a very good reader of code. When it reads a file, it produces, for every
token, a long list of numbers (a "hidden state") that describes what it understood. We add three things:

1. **Cut the model in half.** We only keep the first half of its layers (`depth=0.5`). The lower layers
   already hold what we need, and half a model is twice as fast and needs half the memory.
2. **LoRA adapters.** Instead of changing the model's billions of weights, we attach small trainable
   "adjusters" (LoRA, rank 64 for helpers / 128 for the target) to every linear layer. Only these small
   adjusters learn; the original weights stay frozen.
3. **A head.** We average the hidden states over all tokens of the file (one vector per file), normalise it
   (LayerNorm - without this step the head does not learn, because a few hidden dimensions are huge), and a
   single linear layer turns that vector into one number: the membership score.

Training = show the judge labelled files from `train.csv` (member / non-member) and nudge the adjusters and
the head so members get higher numbers. That is all a judge is.

---

## 3. Walking through the notebook

### Cell 0 - description (markdown)
What the notebook does and where the package goes.

### Cell 1 - configuration (the only cell to edit)
```
MODEL_PATH  = the target model folder the organisers give us
MANIFEST    = the csv of files to score (sample_id, content)
TRAIN       = train.csv (49,040 labelled files)
PKG         = our package folder (the 5 helpers)
OUT         = where submission.csv is written
```
Each can also be set with an environment variable (`MODEL_PATH`, `PC_MANIFEST`, `PC_TRAIN`, `PC_PKG`,
`PC_OUT`). The cell then passes these to the run as command-line arguments.

### Cell 2 - loading helpers (`src/s2_extract.py`)
Two small tools used later:
- `load_tok(path)`: loads a model's tokenizer (the thing that splits code into tokens). If the normal way
  fails (some models need custom code), it retries other ways. It makes sure a padding token exists.
- `load_causal(path)`: loads a model's weights. It works with both old and new versions of the
  `transformers` library (the organisers' container allows 4.48 up to 5.x).

(This cell also defines feature-extraction code that this notebook does not use.)

### Cell 3 - the judge machinery (`src/s2_lora.py`)
- `load_for_training`: loads a model **on the CPU first**, cuts it to its first half of layers, removes the
  output layer that predicts next tokens (a classifier does not need it), then moves it to the GPU.
- `LoRALinear` / `add_lora`: the small adjusters from section 2, attached to every linear layer of every
  remaining decoder layer (attention q/k/v/o and the MLP).
- `Clf`: the head (average over tokens -> LayerNorm -> one linear layer -> one number).
- `train_lora(...)`: trains a judge, or, with `skip_train=True`, just rebuilds a shipped judge from saved
  weights. It returns a `score(texts)` function that gives one number per file.

How `train_lora` trains (target judge only; helpers were trained the same way before the run):
- **Batches:** 4 files at a time, gradients summed over 4 batches -> 16 files per update step.
- **Learning rate:** 5e-5 for the adjusters, 10x higher for the head; a 50-step warm-up, then it decreases
  in a straight line to 5% by the end.
- **3 epochs** over the training files = 8,913 update steps for 47.5k files.
- **Checkpoint picking:** every 1,000 steps the judge scores the **selection rows** (see Cell 4) and we keep
  the best version, not just the last one.
- **Memory tricks:** bf16 numbers, gradient checkpointing (recompute instead of store), and the adjusters
  keep full-precision copies so training is stable.

### Cell 4 - the run itself (`src/s2x_stage2.py`), in order

**Step 0. Set up and report.**
Reads the manifest, splits each `sample_id` (e.g. `go-abd8...`) to get the language (go, java, python, ruby,
rust), prints the GPU name and the package size on disk (120.7 GiB).

**Step 1. Train the target judge (~4.4 h on an A100).**
1. Read `train.csv`, drop rows without content or label.
2. Put aside the **selection rows**: every file whose `md5(sample_id) % 33 == 0` (about 1 in 33, ~1,500
   files). They are never trained on; they only decide which checkpoint is best. The md5 rule makes the
   split the same on every machine and every run.
3. Train on the other ~47,500 files with: half the target's layers, LoRA rank 128, learning rate 5e-5,
   3 epochs, first 512 tokens of each file. Time cap 10 hours (it needs ~4.4 h).
4. Stuck-start guard: at step 1,000, if the selection AUC is below 0.70 the run is stopped and restarted with a
   new seed (up to 3 times), because a run that has not taken off by then stays stuck.
5. Score every manifest file with the best checkpoint; save `target_scores.npy`.
6. Free the GPU and log time and peak memory.

**Step 2. Run the 5 shipped helpers (~15-40 min in total).**
For each file in `<PKG>/adapters/` (alphabetical: cl34, ds33, ds67, qw14, qw32):
1. Load the saved adjusters + head and the helper's settings.
2. Load the trimmed helper model from `<PKG>/models/<name>/`. It is already cut to the layers its adjusters
   use, so no cutting is needed (`depth=1.0` in the saved settings).
3. Rebuild the judge with `skip_train=True` (no training) and score every manifest file.
4. Save `<name>_scores.npy`, delete the model, empty the GPU (one helper on the GPU at a time).

**Step 3. Combine the six opinions.**
The six judges give numbers on different scales, so we only use their **order**:
1. For each judge and each language separately, turn its numbers into ranks between 0 and 1
   (the file it trusts least among the 1,000 Go files gets ~0.001, the one it trusts most gets 1.0).
2. Average the six ranks per file. That average is the final `membership_score`.

Made-up example for one Go file (illustrative numbers):

| judge | target | CodeLlama | Qwen-32B | Qwen-14B | DeepSeek-33B | DeepSeek-6.7B | average |
|---|---|---|---|---|---|---|---|
| rank within Go | 0.91 | 0.97 | 0.88 | 0.95 | 0.90 | 0.86 | **0.912** |

Ranking per language keeps one language's typical scores from crowding out another's.

**Step 4. Write `submission.csv`** with `sample_id,membership_score` for every manifest file, and print
`STATS`: minutes and peak GPU / RAM per step, total minutes, package size.

---

## 4. Training configuration

### 4.1 Target judge (trained inside the Stage-2 run)

Called in `src/s2x_stage2.py`, implemented by `train_lora` in `src/s2_lora.py` (values not set in the call are
that function's defaults).

| setting | value |
|---|---|
| **epochs** | **3** (8,913 update steps over ~47,500 files) |
| training data | train.csv minus the selection rows (rows with no content or label are dropped first) |
| selection rows (pick the best checkpoint) | `md5(sample_id) % 33 == 0`: ~1 in 33 files (~1,500), never trained on |
| model depth | first **50%** of the target's decoder layers (`depth=0.5`); the next-token output layer is removed |
| input | first **512 tokens** of each file (`max_len=512`, `train_chunk="first"`) |
| LoRA rank / alpha / dropout | **128** / 256 (2 x rank) / 0.05 |
| LoRA placed on | every linear layer in each kept decoder layer (attention q/k/v/o and the MLP) |
| LoRA weights | kept in float32 ("master" copies); the base model's own weights are frozen |
| head | mean of the last hidden state over the file's tokens -> LayerNorm -> linear -> one number |
| loss | binary cross-entropy on the member (1) / non-member (0) label; no hard-negative weighting |
| batch | 4 files x 4 gradient-accumulation steps = **16 files per update** |
| optimizer | AdamW, weight decay 0 |
| learning rate | **5e-5** for LoRA; 10 x (5e-4) for the head and LayerNorm |
| schedule | 50-step linear warm-up, then linear decay to 5% of the peak at the last step |
| gradient clipping | max norm 1.0 |
| precision / memory | bf16 autocast, gradient checkpointing on |
| evaluation | every 1,000 steps (and at the end) on the selection rows; the **best** checkpoint by selection AUC is kept |
| stuck-start guard | if selection AUC < 0.70 at step 1,000: stop and restart with seed 100, then 200, then 300 (the last attempt runs without the check) |
| time cap | 10 h counted from the start of the run (the schedule shrinks to fit if training is slower) |
| seed | 0 on the first attempt |
| scoring | best checkpoint, first 512 tokens, files sorted by length and scored 16 at a time |
| measured cost | ~4.4 h on an A100-40GB, peak GPU 11.2 GiB, peak RAM 7.2 GiB |

**What "3 epochs = 8,913 steps" means.** One step = one optimizer update on 16 files. One epoch = one pass over
the 47,522 training rows = ceil(47,522 / 16) = 2,971 steps. Three epochs = 3 x 2,971 = 8,913 steps. The
learning-rate schedule spans those 8,913 steps; checkpoints are evaluated every 1,000 steps and at the end of
each epoch (steps 2,971 and 5,942), and the best one by selection AUC is kept.

**Why 3 epochs and not more (evidence):**

| evidence | 3 epochs | other |
|---|---|---|
| StarCoder2-3b classifier, all layers, A100 (2026-11) | S 0.601 | 5 epochs: 0.600, no gain |
| StarCoder2-7b classifier, A100 (2026-11) | S 0.624 | 5 epochs: 0.445 (the run got stuck; a longer schedule does not prevent that) |
| where the best checkpoint lands in the 3-epoch helper runs | steps 5,942-8,000 of 8,913 | selection AUC is already flat in epoch 3, so a 4th epoch has nothing to add |
| earlier Kaggle T4 tests by the team (leaderboard, inflated by revealed rows but comparable with each other) | 0.670 | 2 epochs: 0.603 |
| time inside the 24 h Stage-2 run | ~4.4 h on an A100 | more epochs cost time with no measured gain |

So fewer epochs under-train (2 < 3), and more epochs do not help (5 = 3) because the selection AUC peaks during
epoch 2-3. Since the best checkpoint is kept, an extra epoch would mostly be wasted time rather than harmful.

### 4.2 Helpers (trained once, before the run, on the Sonic cluster)

**Process, per helper:**
1. Load the public base model, keep the first half of its decoder layers, attach LoRA and the head (same
   machinery as the target judge).
2. Train on train.csv minus the same md5 selection rows (no validation rows, no other data), with the settings
   below. Keep the checkpoint with the best selection AUC.
3. Save the adjusters + head + settings as one `.pt` file.
4. Score the 5,000 validation files to measure the helper honestly (section 5 and SCORES.md).

**Settings** (CodeLlama-34B and Qwen-32B were trained with `src/s2_ref_pretrain.py`; Qwen-14B, DeepSeek-33B and
DeepSeek-6.7B with `src/s2x_ref.py`; both call the same `train_lora`):

| setting | value |
|---|---|
| epochs | 3 (8,913 update steps) |
| training data / selection rows | as for the target judge (train.csv minus the md5 % 33 rows / those rows) |
| depth | first 50% of the decoder layers |
| input | first 512 tokens |
| LoRA rank / alpha / dropout | **64** / 128 / 0.05, on every linear layer of the kept layers |
| head, loss, batch, optimizer, learning rates, schedule, clipping, precision | identical to the target judge (16 files per update, AdamW, 5e-5 LoRA / 5e-4 head, warm-up 50 then linear decay to 5%, clip 1.0, bf16, gradient checkpointing) |
| evaluation | every 500 steps (CodeLlama-34B, Qwen-32B) or every 1,000 steps (the other three); best checkpoint kept |
| hard negatives | none |
| seed | 0 |
| time cap | a generous 16-20 h per helper (none reached it) |

| helper | public base model | layers kept | best step | selection AUC | training time | alone on validation (S) |
|---|---|---|---|---|---|---|
| cl34 | codellama/CodeLlama-34b-hf | 24 / 48 | 6,000 | 0.922 | 973 min | 0.650 |
| qw32 | Qwen/Qwen2.5-Coder-32B | 32 / 64 | 5,942 | 0.925 | 958 min | 0.651 |
| qw14 | Qwen/Qwen2.5-Coder-14B | 24 / 48 | 5,942 | 0.922 | 438 min | 0.660 |
| ds33 | deepseek-ai/deepseek-coder-33b-base | 31 / 62 | 6,000 | 0.924 | 987 min | 0.610 |
| ds67 | deepseek-ai/deepseek-coder-6.7b-base | 16 / 32 | 8,000 | 0.914 | 217 min | 0.612 |

**Trimming and packaging** (`src/s2x_trim.py`):
1. Load each full public model in bf16.
2. Keep only the first k = round(layers x 0.5) decoder layers (the only ones the adjusters ever use) and set
   the model's layer count to k.
3. Save the trimmed model as safetensors (5 GB shards) plus its tokenizer to `<PKG>/models/<name>/`.
4. Save the adjusters + head to `<PKG>/adapters/<name>.pt` with `depth=1.0` (the model is already cut), the path
   of the trimmed model, and where it came from (source model, kept layers, original layers).

```
<PKG>/models/<name>/      trimmed model weights + tokenizer   (CodeLlama 31.9, Qwen-32B 32.0, Qwen-14B 15.2,
                                                               DeepSeek-33B 31.5, DeepSeek-6.7B 6.5 GiB)
<PKG>/adapters/<name>.pt  adjusters + head + settings + where it came from
```
Trimmed and untrimmed helpers give identical rankings (rank correlation 1.0000). Total 121 GB. Local copy:
`models/s2pkg/` (60 files, verified byte for byte against Sonic). The organisers' upload form takes only
5 GB, so the package is sent as a download link (they said this is fine).

**At Stage 2** (Cell 4, Step 2): each helper is rebuilt from its `.pt` file with `skip_train=True` (no training),
in bf16, reading the first 512 tokens of each file, one helper on the GPU at a time.

### 4.3 Combining (Cell 4, Step 3)

For each of the six judges and each language separately: rank the files by score and divide by the number of
files in that language (0 to 1). The final `membership_score` is the plain average of the six ranks. Equal weights
were checked against learned weights on held-out halves of the revealed rows: learned weights scored lower
(SCORES.md, "Simple average vs weighted average").

---

## 5. Scores

| measurement | score |
|---|---|
| honest S on the 2,500 revealed validation rows (no judge ever saw them) | **0.7467** (AUC 0.953, TPR@1%FPR 0.544) |
| same, the 5 helpers without the target judge | 0.7408 |
| full rehearsal: target judge trained inside the run (fresh), everything end to end | 0.7314 (AUC 0.952) |
### Kaggle leaderboard check (2026-11-18)

The notebook cannot run on Kaggle (the helpers need ~32 GB of GPU memory, Kaggle GPUs have 16 GB), so these
are CSV files built by `src/s4_mixsub.py` from the same saved scores the notebook produces (all 5,000
validation rows). Files: `submissions/stage2_main/`.

| submission | what it is | leaderboard |
|---|---|---|
| `sub_main_honest.csv` | honest: the 0.747 mix exactly as the notebook makes it, no labels used | **0.72828** |
| `sub_main_withlabels.csv` | with bias: the same mix with the 2,500 revealed labels pasted in | 0.88990 |
| `sub_helpersonly_honest.csv` | the same mix **without the target judge** (5 helpers only), no labels used | 0.72341 |

- Re-checked on Sonic: the honest file scores exactly 0.7467 on the 2,500 revealed rows.
- The leaderboard is lower (0.728) because it scores all 5,000 rows. So the mix does worse on the 2,500 rows
  whose labels we never saw, around 0.71 (inferred from the two numbers). About 0.73 is the realistic
  expectation for new files, not 0.747.
- The 0.890 only shows how much leaked labels inflate a score. It says nothing about Stage 2.
- Without the target judge the score drops only 0.005 (0.72828 -> 0.72341), the same as on the revealed rows
  (0.7467 -> 0.7408): almost all of the signal comes from the helpers (see section 7, risk 1).

S = 1/2 (AUC + novelty). AUC = how well members are ranked above non-members overall. Novelty = share of
members caught when only 1% of non-members may be flagged, counting less for members the 4 standard attacks
already catch. The second half is the hard part: it only looks at the very top of the ranking.

---

## 6. Resources (measured in the Sonic rehearsal)

| step | time | peak GPU | peak RAM |
|---|---|---|---|
| target judge training + scoring | 4.4 h (A100 40GB) | 11.2 GiB | 7.2 GiB |
| 5 helpers scoring | 15.5 min (H100); slower on an A100 | 37-65 GiB | 12 GiB |
| total | ~4.5-5 h | <= 65 GiB | 12 GiB |

Organisers' job: 1x A100 80GB, 128 GB RAM, 200 GB disk, 24 h, internet off -> fits. A 40 GB A100 is not
enough (CodeLlama-34B runs out of memory). Kaggle T4 (16 GB) cannot run it.

---

## 7. Known risks

1. **Competition rules.** Without the target judge, the five helpers alone score 0.741 of the 0.747. The
   organiser's test is that a pipeline must not detect membership without the target model, and his latest
   answer allows reference models only if they never score membership on their own. See `RULES.md`.
2. **Training can get stuck at the start (now guarded).** In later experiments about 1 in 5 target-judge
   trainings stayed stuck (selection AUC ~0.6 at step 1,000 instead of ~0.77) and ended far worse. Since
   2026-11-18 the notebook checks the selection AUC at step 1,000 and, if it is below 0.70, restarts the target
   training with a new seed (up to 3 restarts; the last attempt runs without the check). A restart costs about
   an hour. This guard was added after the rehearsal and has not been re-run inside the notebook.
3. **Not tested in the organisers' container** (it is not publicly downloadable). The code was tested on
   transformers 4.48 and 5.16, the range the container allows.
4. **Not run end to end as a notebook file.** The script form was rehearsed fully; the notebook form was
   checked with saved target scores plus one helper (matched the rehearsal, rank correlation 0.99995).

---

## 8. Words used on this page

| word | meaning |
|---|---|
| member / non-member | file was / was not in the target model's training data |
| manifest | the list of files we must score |
| target model | the model the organisers attach; unknown to us in advance |
| helper | one of our 5 shipped public code models with a trained head |
| LoRA / adjusters | small trainable add-ons; the big model's own weights stay frozen |
| head | the final small layer that turns a file's summary vector into one number |
| selection rows | ~1 in 33 train files kept aside to pick the best checkpoint |
| epoch | one pass over all training files |
| per-language rank | a file's position among same-language files, scaled to 0-1 |
| AUC / TPR@1%FPR / S | see section 5 |
