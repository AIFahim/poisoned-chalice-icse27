# E57 - LoRA classifier sweep on the target models (depth, length, epochs, rank, lr)

Full write-up: `icse27_draft/experiments.md`, section **E57**.

Files in this folder are copies; the original path is listed. Model weights, adapters and large
feature files are not copied - see the 'Weights / artifacts' paragraph in experiments.md.

| file | copied from |
|---|---|
| `sonic_runs_table.csv` | `(generated for this log: sonic_runs_table.csv)` |
| `t2_mel4b_d100_val.npy` | `models/s2r/x/t2_mel4b_d100_val.npy` |
| `t2_mel4b_d100b_val.npy` | `models/s2r/x/t2_mel4b_d100b_val.npy` |
| `t2_mel4b_d75_val.npy` | `models/s2r/x/t2_mel4b_d75_val.npy` |
| `t2_mel4b_tail_val.npy` | `models/s2r/x/t2_mel4b_tail_val.npy` |
| `t2_sc3b_d100_e5_val.npy` | `models/s2r/x/t2_sc3b_d100_e5_val.npy` |
| `t2_sc3b_d100_l1024_val.npy` | `models/s2r/x/t2_sc3b_d100_l1024_val.npy` |
| `t2_sc3b_d100_l1024r_val.npy` | `models/s2r/x/t2_sc3b_d100_l1024r_val.npy` |
| `t2_sc3b_d100_lr1e4_val.npy` | `models/s2r/x/t2_sc3b_d100_lr1e4_val.npy` |
| `t2_sc3b_d100_r256_val.npy` | `models/s2r/x/t2_sc3b_d100_r256_val.npy` |
| `t2_sc3b_d100_tail_val.npy` | `models/s2r/x/t2_sc3b_d100_tail_val.npy` |
| `t2_sc3b_d100_val.npy` | `models/s2r/x/t2_sc3b_d100_val.npy` |
| `t2_sc3b_d75_val.npy` | `models/s2r/x/t2_sc3b_d75_val.npy` |
| `t2_sc3b_l1024_val.npy` | `models/s2r/x/t2_sc3b_l1024_val.npy` |
| `t2_sc7b_d100_val.npy` | `models/s2r/x/t2_sc7b_d100_val.npy` |
| `t2_sc7b_d75_val.npy` | `models/s2r/x/t2_sc7b_d75_val.npy` |
| `t2_sc7b_d75b_val.npy` | `models/s2r/x/t2_sc7b_d75b_val.npy` |
| `t2_sc7b_e5_val.npy` | `models/s2r/x/t2_sc7b_e5_val.npy` |
| `t2_sc7b_e5b_val.npy` | `models/s2r/x/t2_sc7b_e5b_val.npy` |
| `t2_sc7b_l1024_val.npy` | `models/s2r/x/t2_sc7b_l1024_val.npy` |
| `t2_sc7b_l1024b_val.npy` | `models/s2r/x/t2_sc7b_l1024b_val.npy` |
| `t2_smol17_d100_val.npy` | `models/s2r/x/t2_smol17_d100_val.npy` |
| `x_t2_mel4b_d100_1101664.log` | `models/sonic_mia_s2r/x_t2_mel4b_d100_1101664.log` |
| `x_t2_mel4b_d100b_1110914.log` | `models/sonic_mia_s2r/x_t2_mel4b_d100b_1110914.log` |
| `x_t2_mel4b_d75_1110470.log` | `models/sonic_mia_s2r/x_t2_mel4b_d75_1110470.log` |
| `x_t2_mel4b_tail_1110491.log` | `models/sonic_mia_s2r/x_t2_mel4b_tail_1110491.log` |
| `x_t2_sc3b_d100_1101662.log` | `models/sonic_mia_s2r/x_t2_sc3b_d100_1101662.log` |
| `x_t2_sc3b_d100_e5_1110465.log` | `models/sonic_mia_s2r/x_t2_sc3b_d100_e5_1110465.log` |
| `x_t2_sc3b_d100_l1024_1110464.log` | `models/sonic_mia_s2r/x_t2_sc3b_d100_l1024_1110464.log` |
| `x_t2_sc3b_d100_l1024r_1121427.log` | `models/sonic_mia_s2r/x_t2_sc3b_d100_l1024r_1121427.log` |
| `x_t2_sc3b_d100_lr1e4_1110467.log` | `models/sonic_mia_s2r/x_t2_sc3b_d100_lr1e4_1110467.log` |
| `x_t2_sc3b_d100_mid_1110487.log` | `models/sonic_mia_s2r/x_t2_sc3b_d100_mid_1110487.log` |
| `x_t2_sc3b_d100_r256_1110466.log` | `models/sonic_mia_s2r/x_t2_sc3b_d100_r256_1110466.log` |
| `x_t2_sc3b_d100_s1_1110488.log` | `models/sonic_mia_s2r/x_t2_sc3b_d100_s1_1110488.log` |
| `x_t2_sc3b_d100_s2_1110489.log` | `models/sonic_mia_s2r/x_t2_sc3b_d100_s2_1110489.log` |
| `x_t2_sc3b_d100_tail_1110486.log` | `models/sonic_mia_s2r/x_t2_sc3b_d100_tail_1110486.log` |
| `x_t2_sc3b_d75_1101661.log` | `models/sonic_mia_s2r/x_t2_sc3b_d75_1101661.log` |
| `x_t2_sc3b_l1024_1101663.log` | `models/sonic_mia_s2r/x_t2_sc3b_l1024_1101663.log` |
| `x_t2_sc7b_d100_1101658.log` | `models/sonic_mia_s2r/x_t2_sc7b_d100_1101658.log` |
| `x_t2_sc7b_d75_1101657.log` | `models/sonic_mia_s2r/x_t2_sc7b_d75_1101657.log` |
| `x_t2_sc7b_d75b_1110458.log` | `models/sonic_mia_s2r/x_t2_sc7b_d75b_1110458.log` |
| `x_t2_sc7b_e5_1101660.log` | `models/sonic_mia_s2r/x_t2_sc7b_e5_1101660.log` |
| `x_t2_sc7b_e5b_1110459.log` | `models/sonic_mia_s2r/x_t2_sc7b_e5b_1110459.log` |
| `x_t2_sc7b_l1024_1101659.log` | `models/sonic_mia_s2r/x_t2_sc7b_l1024_1101659.log` |
| `x_t2_sc7b_l1024b_1110460.log` | `models/sonic_mia_s2r/x_t2_sc7b_l1024b_1110460.log` |
| `x_t2_sc7b_tail_1110490.log` | `models/sonic_mia_s2r/x_t2_sc7b_tail_1110490.log` |
| `x_t2_smol17_d100_1110471.log` | `models/sonic_mia_s2r/x_t2_smol17_d100_1110471.log` |

