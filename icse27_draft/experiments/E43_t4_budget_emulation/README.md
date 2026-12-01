# E43 - T4-budget emulation runs e1-e8 and data-parallel k01-k04 (leaky)

Full write-up: `icse27_draft/experiments.md`, section **E43**.

Files in this folder are copies; the original path is listed. Model weights, adapters and large
feature files are not copied - see the 'Weights / artifacts' paragraph in experiments.md.

| file | copied from |
|---|---|
| `e1_r128_hn_958677.log` | `models/sonic_mia_s2r/var/e1_r128_hn_958677.log` |
| `e2_r128_lr1e4_hn_958678.log` | `models/sonic_mia_s2r/var/e2_r128_lr1e4_hn_958678.log` |
| `e3_r128_d033_hn_958679.log` | `models/sonic_mia_s2r/var/e3_r128_d033_hn_958679.log` |
| `e4_r128_len384_hn_958680.log` | `models/sonic_mia_s2r/var/e4_r128_len384_hn_958680.log` |
| `e5_r128_len256_hn_959487.log` | `models/sonic_mia_s2r/var/e5_r128_len256_hn_959487.log` |
| `e6_r128_len384_959488.log` | `models/sonic_mia_s2r/var/e6_r128_len384_959488.log` |
| `e7_r128_len192_hn_959489.log` | `models/sonic_mia_s2r/var/e7_r128_len192_hn_959489.log` |
| `e8_r128_len256_960421.log` | `models/sonic_mia_s2r/var/e8_r128_len256_960421.log` |
| `k02_v100x2_958567.log` | `models/sonic_mia_s2r/var/k02_v100x2_958567.log` |
| `k03_v100x2_959905.log` | `models/sonic_mia_s2r/var/k03_v100x2_959905.log` |
| `k04_l40s_960521.log` | `models/sonic_mia_s2r/var/k04_l40s_960521.log` |
| `k04_v100x2_960522.log` | `models/sonic_mia_s2r/var/k04_v100x2_960522.log` |
| `sub_e1_r128_hn.csv` | `poison-chalice-samia/e1_r128_hn/sub_e1_r128_hn.csv` |
| `sub_e4_r128_len384_hn.csv` | `poison-chalice-samia/e4_r128_len384_hn/sub_e4_r128_len384_hn.csv` |
| `sub_e5_r128_len256_hn.csv` | `poison-chalice-samia/e5_r128_len256_hn/sub_e5_r128_len256_hn.csv` |
| `sub_e6_r128_len384.csv` | `poison-chalice-samia/e6_r128_len384/sub_e6_r128_len384.csv` |
| `sub_e7_r128_len192_hn.csv` | `poison-chalice-samia/e7_r128_len192_hn/sub_e7_r128_len192_hn.csv` |
| `sub_e8_r128_len256.csv` | `poison-chalice-samia/e8_r128_len256/sub_e8_r128_len256.csv` |
| `sub_k01_kaggleT4.csv` | `poison-chalice-samia/k01_t4dp_3ep_hn/sub_k01_kaggleT4.csv` |
| `sub_k02_v100x2.csv` | `poison-chalice-samia/k02_t4dp_r128_3ep/sub_k02_v100x2.csv` |
| `sub_k03_v100x2.csv` | `poison-chalice-samia/k03_t4dp_r128_len384_hn/sub_k03_v100x2.csv` |
| `sub_k04_t4dp_r128_len256_hn_v100x2.csv` | `poison-chalice-samia/k04_t4dp_r128_len256_hn/sub_k04_t4dp_r128_len256_hn_v100x2.csv` |

