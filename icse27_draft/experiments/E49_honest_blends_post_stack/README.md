# E49 - Honest blends, transductive post-processing and stacking (S 0.7467)

Full write-up: `icse27_draft/experiments.md`, section **E49**.

Files in this folder are copies; the original path is listed. Model weights, adapters and large
feature files are not copied - see the 'Weights / artifacts' paragraph in experiments.md.

| file | copied from |
|---|---|
| `s2x_blend.py` | `src/s2x_blend.py` |
| `s2x_post.py` | `src/s2x_post.py` |
| `s2x_stack.py` | `src/s2x_stack.py` |
| `s3_components.py` | `src/s3_components.py` |
| `s3_inventory.py` | `src/s3_inventory.py` |


- `s6_bootstrap.py`, `bootstrap_ci.txt`: stratified bootstrap (B=1000) 95% CIs for each judge and the fusion, and the paired test fusion vs best judge (added 2026-11-23).
