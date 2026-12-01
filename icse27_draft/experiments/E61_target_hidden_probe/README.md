# E61 - Hidden-state probe on the target (bagged MLP)

Full write-up: `icse27_draft/experiments.md`, section **E61**.

Files in this folder are copies; the original path is listed. Model weights, adapters and large
feature files are not copied - see the 'Weights / artifacts' paragraph in experiments.md.

| file | copied from |
|---|---|
| `p_mel4b_hmm_val.npy` | `models/s2r/x/p_mel4b_hmm_val.npy` |
| `p_mel4b_val.npy` | `models/s2r/x/p_mel4b_val.npy` |
| `p_mel4b_vf0_val.npy` | `models/s2r/x/p_mel4b_vf0_val.npy` |
| `p_mel4b_vf1_val.npy` | `models/s2r/x/p_mel4b_vf1_val.npy` |
| `p_mel4b_w2k_val.npy` | `models/s2r/x/p_mel4b_w2k_val.npy` |
| `p_sc3b_hmm_val.npy` | `models/s2r/x/p_sc3b_hmm_val.npy` |
| `p_sc3b_val.npy` | `models/s2r/x/p_sc3b_val.npy` |
| `p_sc3b_vf0_val.npy` | `models/s2r/x/p_sc3b_vf0_val.npy` |
| `p_sc3b_vf1_val.npy` | `models/s2r/x/p_sc3b_vf1_val.npy` |
| `p_sc3b_w2k_val.npy` | `models/s2r/x/p_sc3b_w2k_val.npy` |
| `p_sc7b_hmm_val.npy` | `models/s2r/x/p_sc7b_hmm_val.npy` |
| `p_sc7b_val.npy` | `models/s2r/x/p_sc7b_val.npy` |
| `p_sc7b_vf0_val.npy` | `models/s2r/x/p_sc7b_vf0_val.npy` |
| `p_sc7b_vf1_val.npy` | `models/s2r/x/p_sc7b_vf1_val.npy` |
| `p_sc7b_w2k_val.npy` | `models/s2r/x/p_sc7b_w2k_val.npy` |
| `p_smol17_val.npy` | `models/s2r/x/p_smol17_val.npy` |
| `probe_p_mel4b_1101689.log` | `models/sonic_mia_s2r/probe_p_mel4b_1101689.log` |
| `probe_p_mel4b_hmm_1104784.log` | `models/sonic_mia_s2r/probe_p_mel4b_hmm_1104784.log` |
| `probe_p_mel4b_vf0_1104786.log` | `models/sonic_mia_s2r/probe_p_mel4b_vf0_1104786.log` |
| `probe_p_mel4b_vf1_1104787.log` | `models/sonic_mia_s2r/probe_p_mel4b_vf1_1104787.log` |
| `probe_p_mel4b_w2k_1104785.log` | `models/sonic_mia_s2r/probe_p_mel4b_w2k_1104785.log` |
| `probe_p_sc3b_1101687.log` | `models/sonic_mia_s2r/probe_p_sc3b_1101687.log` |
| `probe_p_sc3b_hmm_1104776.log` | `models/sonic_mia_s2r/probe_p_sc3b_hmm_1104776.log` |
| `probe_p_sc3b_vf0_1104778.log` | `models/sonic_mia_s2r/probe_p_sc3b_vf0_1104778.log` |
| `probe_p_sc3b_vf1_1104779.log` | `models/sonic_mia_s2r/probe_p_sc3b_vf1_1104779.log` |
| `probe_p_sc3b_w2k_1104777.log` | `models/sonic_mia_s2r/probe_p_sc3b_w2k_1104777.log` |
| `probe_p_sc7b_1101688.log` | `models/sonic_mia_s2r/probe_p_sc7b_1101688.log` |
| `probe_p_sc7b_hmm_1104780.log` | `models/sonic_mia_s2r/probe_p_sc7b_hmm_1104780.log` |
| `probe_p_sc7b_vf0_1104782.log` | `models/sonic_mia_s2r/probe_p_sc7b_vf0_1104782.log` |
| `probe_p_sc7b_vf1_1104783.log` | `models/sonic_mia_s2r/probe_p_sc7b_vf1_1104783.log` |
| `probe_p_sc7b_w2k_1104781.log` | `models/sonic_mia_s2r/probe_p_sc7b_w2k_1104781.log` |
| `probe_p_smol17_1101690.log` | `models/sonic_mia_s2r/probe_p_smol17_1101690.log` |
| `run_probe.sh` | `scripts/sonic/run_probe.sh` |
| `s4_probe.py` | `src/s4_probe.py` |

