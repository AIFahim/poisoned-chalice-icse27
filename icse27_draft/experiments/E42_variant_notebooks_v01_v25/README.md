# E42 - Variant notebooks v01-v25 (pre-holdout, leaky)

Full write-up: `icse27_draft/experiments.md`, section **E42**.

Files in this folder are copies; the original path is listed. Model weights, adapters and large
feature files are not copied - see the 'Weights / artifacts' paragraph in experiments.md.

| file | copied from |
|---|---|
| `run_nb.py` | `models/sonic_mia_s2r/devtest/run_nb.py` |
| `run_var.sh` | `models/sonic_mia_s2r/var/run_var.sh` |
| `sub_v03_lora_3ep.csv` | `poison-chalice-samia/v03_lora_3ep/sub_v03_lora_3ep.csv` |
| `sub_v04_lora_ctx1024.csv` | `poison-chalice-samia/v04_lora_ctx1024/sub_v04_lora_ctx1024.csv` |
| `sub_v06_kaggleT4.csv` | `poison-chalice-samia/v06_lora_hardneg/sub_v06_kaggleT4.csv` |
| `sub_v06_lora_hardneg.csv` | `poison-chalice-samia/v06_lora_hardneg/sub_v06_lora_hardneg.csv` |
| `sub_v07_lora_wholefile.csv` | `poison-chalice-samia/v07_lora_wholefile/sub_v07_lora_wholefile.csv` |
| `sub_v08_lora_r128.csv` | `poison-chalice-samia/v08_lora_r128/sub_v08_lora_r128.csv` |
| `sub_v09_lora_2runs.csv` | `poison-chalice-samia/v09_lora_2runs/sub_v09_lora_2runs.csv` |
| `sub_v15_3ep_hn_ftprobe.csv` | `poison-chalice-samia/v15_3ep_hn_ftprobe/sub_v15_3ep_hn_ftprobe.csv` |
| `sub_v16_r128_3ep_hn.csv` | `poison-chalice-samia/v16_r128_3ep_hn/sub_v16_r128_3ep_hn.csv` |
| `sub_v17_r128_3ep.csv` | `poison-chalice-samia/v17_r128_3ep/sub_v17_r128_3ep.csv` |
| `sub_v19_r128_5ep_hn.csv` | `poison-chalice-samia/v19_r128_5ep_hn/sub_v19_r128_5ep_hn.csv` |
| `sub_v20_r128_3ep_hn_ctx1024.csv` | `poison-chalice-samia/v20_r128_3ep_hn_ctx1024/sub_v20_r128_3ep_hn_ctx1024.csv` |
| `sub_v21_r128_5ep.csv` | `poison-chalice-samia/v21_r128_5ep/sub_v21_r128_5ep.csv` |
| `sub_v22_r128_3ep_ctx1024.csv` | `poison-chalice-samia/v22_r128_3ep_ctx1024/sub_v22_r128_3ep_ctx1024.csv` |
| `sub_v23_r128_3ep_selftrain.csv` | `poison-chalice-samia/v23_r128_3ep_selftrain/sub_v23_r128_3ep_selftrain.csv` |
| `sub_v24_r128_8ep_hn.csv` | `poison-chalice-samia/v24_r128_8ep_hn/sub_v24_r128_8ep_hn.csv` |
| `sub_v25_r128_len256_6ep_hn.csv` | `poison-chalice-samia/v25_r128_len256_6ep_hn/sub_v25_r128_len256_6ep_hn.csv` |
| `v01_base_955975.log` | `models/sonic_mia_s2r/var/v01_base_955975.log` |
| `v03_lora_3ep_955979.log` | `models/sonic_mia_s2r/var/v03_lora_3ep_955979.log` |
| `v04_lora_ctx1024_955980.log` | `models/sonic_mia_s2r/var/v04_lora_ctx1024_955980.log` |
| `v06_lora_hardneg_955976.log` | `models/sonic_mia_s2r/var/v06_lora_hardneg_955976.log` |
| `v07_lora_wholefile_955977.log` | `models/sonic_mia_s2r/var/v07_lora_wholefile_955977.log` |
| `v08_lora_r128_955981.log` | `models/sonic_mia_s2r/var/v08_lora_r128_955981.log` |
| `v09_lora_2runs_955978.log` | `models/sonic_mia_s2r/var/v09_lora_2runs_955978.log` |
| `v11_3ep_hardneg_958296.log` | `models/sonic_mia_s2r/var/v11_3ep_hardneg_958296.log` |
| `v15_3ep_hn_ftprobe_958380.log` | `models/sonic_mia_s2r/var/v15_3ep_hn_ftprobe_958380.log` |
| `v16_r128_3ep_hn_958433.log` | `models/sonic_mia_s2r/var/v16_r128_3ep_hn_958433.log` |
| `v17_r128_3ep_958434.log` | `models/sonic_mia_s2r/var/v17_r128_3ep_958434.log` |
| `v18_r256_lr7_2ep_958435.log` | `models/sonic_mia_s2r/var/v18_r256_lr7_2ep_958435.log` |
| `v19_r128_5ep_hn_958506.cpu_failed.log` | `models/sonic_mia_s2r/var/v19_r128_5ep_hn_958506.cpu_failed.log` |
| `v19_r128_5ep_hn_958514.log` | `models/sonic_mia_s2r/var/v19_r128_5ep_hn_958514.log` |
| `v20_r128_3ep_hn_ctx1024_958507.log` | `models/sonic_mia_s2r/var/v20_r128_3ep_hn_ctx1024_958507.log` |
| `v21_r128_5ep_958523.log` | `models/sonic_mia_s2r/var/v21_r128_5ep_958523.log` |
| `v22_r128_3ep_ctx1024_958524.log` | `models/sonic_mia_s2r/var/v22_r128_3ep_ctx1024_958524.log` |
| `v23_r128_3ep_selftrain_958563.log` | `models/sonic_mia_s2r/var/v23_r128_3ep_selftrain_958563.log` |
| `v24_r128_8ep_hn_958602.log` | `models/sonic_mia_s2r/var/v24_r128_8ep_hn_958602.log` |
| `v25_r128_len256_6ep_hn_959967.log` | `models/sonic_mia_s2r/var/v25_r128_len256_6ep_hn_959967.log` |

