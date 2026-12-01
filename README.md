# AlienX - Poisoned Chalice ICSE 2027: full research archive (branch `research-archive`)

This branch is a copy of the whole project folder (`poisoned_chalice_icse27/`) as of 2026-12-01, with the same
folder layout. It is private working material. The clean, submission-only version is on `main`.

| path | contents |
|---|---|
| `KEEP_research/final_package/` | the Stage-2 reproduction package as submitted |
| `KEEP_research/for_research/` | all research: experiments, notebooks, docs, paper drafts (`icse27_draft/`), small model outputs. Its history is this repo's earlier history |
| `KEEP_research/*.sh`, `*.log`, `*.sha256` | package zip build and Google Drive upload scripts and logs |
| `pc_starter_blobs/` | the organisers' starter-kit blobs (small ones only) |
| `.orca/` | reference PDFs and screenshots |
| `2026-11-28-...txt` | a saved working-session log |

Files over 50 MB (314 GB in total: base models, our adapters and research checkpoints, the package zip, the
competition data) are not in git. `LARGE_FILES.md` lists every one with its size, sha256 and where it comes
from, and `LARGE_FILES.sha256` lets a restored copy be checked.
