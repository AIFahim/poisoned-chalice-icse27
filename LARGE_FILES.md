# Large files kept out of git

Every file over 50 MB in the original project folder is left out of this branch (GitHub rejects files over
100 MB, and the total is about 314 GB). They stay on the original machine under
`~/dev/personal/poisoned_chalice_icse27/` at the same relative paths listed here. `LARGE_FILES.sha256` holds the same
hashes, so a copy placed at those paths can be checked with `sha256sum -c LARGE_FILES.sha256` from the repo root.

| group | files | size |
|---|---:|---:|
| package zip (duplicate) | 1 | 129.9 GB |
| base models (public) | 28 | 125.7 GB |
| research checkpoints (ours) | 142 | 49.5 GB |
| starter-kit blobs | 3 | 4.0 GB |
| adapters (ours) | 5 | 3.8 GB |
| competition data | 2 | 0.7 GB |

Total: 181 files, 313.7 GB.

| path | size (bytes) | sha256 | notes |
|---|---:|---|---|
| `KEEP_research/alienx_final_package.zip` | 129929609219 | `df3db34a36172034f2f70ec5e7e05eb964a237d100dde86d2384e63e4852cdfd` | zip of KEEP_research/final_package (duplicate); on Google Drive via upload_to_drive.sh |
| `KEEP_research/final_package/alienx_s2pkg/adapters/cl34.pt` | 871552770 | `59d08984ccd6d9d08b61a259cb2a3e292a6668945c35b02d1d296e96c5885970` | OUR adapter weights; not reproducible without retraining; not public until acceptance |
| `KEEP_research/final_package/alienx_s2pkg/adapters/ds33.pt` | 985532440 | `9f9f2d61d4acc72be5d073e907edb3ca816d08c8ff4fa6106235e1aecff16ef8` | OUR adapter weights; not reproducible without retraining; not public until acceptance |
| `KEEP_research/final_package/alienx_s2pkg/adapters/ds67.pt` | 319923762 | `7dfcc764c92772aadbd341e932b96159ce1f98269e4159d59e11a883aad73482` | OUR adapter weights; not reproducible without retraining; not public until acceptance |
| `KEEP_research/final_package/alienx_s2pkg/adapters/qw14.pt` | 550651458 | `cfe45ab06f1c9dbd53599c5352d2a775c9123684e9e1cfa6236e574897931c3f` | OUR adapter weights; not reproducible without retraining; not public until acceptance |
| `KEEP_research/final_package/alienx_s2pkg/adapters/qw32.pt` | 1073919762 | `1894ee257616aaf0295c4243d403620adfd21b32bb4ac388002e9985af007e2a` | OUR adapter weights; not reproducible without retraining; not public until acceptance |
| `KEEP_research/final_package/alienx_s2pkg/models/cl34/model-00001-of-00008.safetensors` | 4915825600 | `c21c7742cb2cb3e4f2c88e082538b69e1b0c2e096052a3d384bfbc1a517b7b84` | public base model `codellama/CodeLlama-34b-hf`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/cl34/model-00002-of-00008.safetensors` | 4798402192 | `dcce4c0bdec681a5b69a9d31e9712adf92082ecc20433609a9a13a22b59926bf` | public base model `codellama/CodeLlama-34b-hf`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/cl34/model-00003-of-00008.safetensors` | 4890676768 | `c123a5e119364d48964e2f7b6468212e806988498fbbd8fcc7a8a69aa07a5be0` | public base model `codellama/CodeLlama-34b-hf`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/cl34/model-00004-of-00008.safetensors` | 4798402216 | `144eddc171e0b70366b4e87005a459b22fc247b2ae857566b5b6ba8920cc9b68` | public base model `codellama/CodeLlama-34b-hf`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/cl34/model-00005-of-00008.safetensors` | 4890676800 | `5e0a6d3bbd4fd2e00514439de4873a63271e819ee0254f8c45f9862ce57061fd` | public base model `codellama/CodeLlama-34b-hf`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/cl34/model-00006-of-00008.safetensors` | 4798402224 | `4ce1645bf0e97db6efda2e59ad3057e924cc1c0a98f8bfd50f7d04482675e313` | public base model `codellama/CodeLlama-34b-hf`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/cl34/model-00007-of-00008.safetensors` | 4890676800 | `26d629b388d5531ba22b31e04a969f7149aaedcf1a2e20d26f0c37afba16b55a` | public base model `codellama/CodeLlama-34b-hf`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/cl34/model-00008-of-00008.safetensors` | 285229528 | `ca20b5d637821e745762bb4fa8e76994d9b036ba8d542bb32830fe125f56df65` | public base model `codellama/CodeLlama-34b-hf`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/ds33/model-00001-of-00007.safetensors` | 4947300304 | `c88f24d83152617feb30bb437d5c842155e17a6790d11caa7dead36a2d81f4e2` | public base model `deepseek-ai/deepseek-coder-33b-base`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/ds33/model-00002-of-00007.safetensors` | 4738124448 | `5b9b21784059012adcee4a9a34e755443c04d624532bac60e459e23349af2bc7` | public base model `deepseek-ai/deepseek-coder-33b-base`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/ds33/model-00003-of-00007.safetensors` | 4910615216 | `06cd88df99f7038c1f5876b3aad536b0a58740e902951ee1531d320af914c204` | public base model `deepseek-ai/deepseek-coder-33b-base`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/ds33/model-00004-of-00007.safetensors` | 4910615232 | `a8689a869b719e5c899969c903a5a15b4fe2b76194ea6b282d1ca8ed0a8ac393` | public base model `deepseek-ai/deepseek-coder-33b-base`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/ds33/model-00005-of-00007.safetensors` | 4752819120 | `08d12dce236e8408939f3168350203ede0ecf5be950c6701f92a6acd51da8332` | public base model `deepseek-ai/deepseek-coder-33b-base`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/ds33/model-00006-of-00007.safetensors` | 4793160040 | `3fc38bfc4484941c6485d0e8e589a8cf3b68acd760228d1f7b8b8e1dcda4ad56` | public base model `deepseek-ai/deepseek-coder-33b-base`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/ds33/model-00007-of-00007.safetensors` | 4752819104 | `f1dc7863755fec4420d870fad11c2c2c404ce0c73b288b58cf09cae4798893e5` | public base model `deepseek-ai/deepseek-coder-33b-base`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/ds67/model-00001-of-00002.safetensors` | 4980936208 | `8e6767fd0fcf27f0b5d38a70ed781df33580905731334c9a8127368858da86f1` | public base model `deepseek-ai/deepseek-coder-6.7b-base`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/ds67/model-00002-of-00002.safetensors` | 2023838824 | `504d9e6da071bd44339eb4b53bb38e5147893d08686197cbb07858a4d893a494` | public base model `deepseek-ai/deepseek-coder-6.7b-base`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/qw14/model-00001-of-00004.safetensors` | 4907454944 | `d381a7fd5d6c03d6d6ab2ef8dec964a25c18df28094140cda18793be12847d52` | public base model `Qwen/Qwen2.5-Coder-14B`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/qw14/model-00002-of-00004.safetensors` | 4954847304 | `3e474bebe2d2eecfa631238de56fa34d5f2f0069ab5006c30350dac6123738a6` | public base model `Qwen/Qwen2.5-Coder-14B`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/qw14/model-00003-of-00004.safetensors` | 4954847392 | `50299e0552f91854f27c2bf290fa0ca75c35c8fa020c5eb53e4078303365f515` | public base model `Qwen/Qwen2.5-Coder-14B`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/qw14/model-00004-of-00004.safetensors` | 1510057888 | `7b64dfa4a8f341ad1c60f0fda09558eb593773782bbe621754b93a2353726824` | public base model `Qwen/Qwen2.5-Coder-14B`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/qw32/model-00001-of-00007.safetensors` | 4949338472 | `881374201a8ca642e7b8d274a491fa89199ea4f5a7b296f92d6f004dd60d8fa2` | public base model `Qwen/Qwen2.5-Coder-32B`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/qw32/model-00002-of-00007.safetensors` | 4991425920 | `4274cdfd84d597491b4a5042d30f6d56ae72915cc35589388c17cdb34d4a39d0` | public base model `Qwen/Qwen2.5-Coder-32B`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/qw32/model-00003-of-00007.safetensors` | 4876059368 | `5b0b2a9c438b2aa190171449ce9abee5a7794a39dafa054a304be8cb5376016d` | public base model `Qwen/Qwen2.5-Coder-32B`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/qw32/model-00004-of-00007.safetensors` | 4876059408 | `506d2e0188c5e5b8e091fe199210b7161c0ebd947d1732e9748f8ff11b7dfed7` | public base model `Qwen/Qwen2.5-Coder-32B`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/qw32/model-00005-of-00007.safetensors` | 4876059408 | `39a7bd94105dfbbe36ea660d9862fdfb6221954fdd08b4d1a2ac57fb61d381d4` | public base model `Qwen/Qwen2.5-Coder-32B`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/qw32/model-00006-of-00007.safetensors` | 4876059408 | `02eaf9e1b9c5eb3f4b713e40a0a839bb3ec2c98cf5c4ee94c8848722c96043f3` | public base model `Qwen/Qwen2.5-Coder-32B`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/alienx_s2pkg/models/qw32/model-00007-of-00007.safetensors` | 4876059392 | `512b2b12cf23b55ee737960563f8566fbe4ed80584ffb762a3cbfc8cc806605c` | public base model `Qwen/Qwen2.5-Coder-32B`, layer-trimmed (see final_package/TRAINING.md) |
| `KEEP_research/final_package/data/train.csv` | 331157154 | `c4b45890bfafc44871f86b8abe2b6fb3431b1441e49d17bd548082c8c40cfdb9` | competition data (Poisoned-Chalice/ICSE-2027-public); not redistributable |
| `KEEP_research/for_research/data/train.csv` | 331157154 | `c4b45890bfafc44871f86b8abe2b6fb3431b1441e49d17bd548082c8c40cfdb9` | competition data (Poisoned-Chalice/ICSE-2027-public); not redistributable |
| `KEEP_research/for_research/models/s2r/ckpt/h2_t4_len512/lora_run0.pt` | 381516794 | `93b841ed7600abb0f44edc0fefd06ab58f8f57f877ee05fff8c3d35fffdbe9c1` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h2_t4_len512/probe_hn0_s0.pt` | 101002232 | `f623fecb6f0bd1acf5f98563062b5e6fa25c6f0be52fed05dbda8c24dd04a6bf` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h2_t4_len512/probe_hn0_s1.pt` | 101002232 | `55ae7cf2fe901b6d561dde13403b1cd017299e2836a18f1af0d5d790e1cca090` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h2_t4_len512/probe_hn0_s2.pt` | 101002232 | `f73c9555afab0ee1dc1db2b1b498e72b909d833a5927bf915c31629eae3d9392` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h2_t4_len512/probe_hn3_s0.pt` | 101002232 | `76a39242bd8e01996694213b99e509265bbd8a9c7f7366c2d311802008ce9164` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h2_t4_len512/probe_hn3_s1.pt` | 101002232 | `702d060f8830f15330457a92a8264cbe01a2d4fecec0e872373f8524a6cd0c93` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h2_t4_len512/probe_hn3_s2.pt` | 101002232 | `56b27bac9f3aca134298fe47bd10e637a82a1d683a5f37a3b9c1bfc18d6b6de6` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h3_full_r128_5ep/lora_run0.pt` | 381517626 | `d92e7f78fd1eeeb5367207ca9308a6eb3c05a96dab5dfe6fbd814196ea7efdca` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h3_full_r128_5ep/probe_hn0_s0.pt` | 101002232 | `f623fecb6f0bd1acf5f98563062b5e6fa25c6f0be52fed05dbda8c24dd04a6bf` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h3_full_r128_5ep/probe_hn0_s1.pt` | 101002232 | `55ae7cf2fe901b6d561dde13403b1cd017299e2836a18f1af0d5d790e1cca090` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h3_full_r128_5ep/probe_hn0_s2.pt` | 101002232 | `f73c9555afab0ee1dc1db2b1b498e72b909d833a5927bf915c31629eae3d9392` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h3_full_r128_5ep/probe_hn3_s0.pt` | 101002232 | `76a39242bd8e01996694213b99e509265bbd8a9c7f7366c2d311802008ce9164` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h3_full_r128_5ep/probe_hn3_s1.pt` | 101002232 | `702d060f8830f15330457a92a8264cbe01a2d4fecec0e872373f8524a6cd0c93` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h3_full_r128_5ep/probe_hn3_s2.pt` | 101002232 | `56b27bac9f3aca134298fe47bd10e637a82a1d683a5f37a3b9c1bfc18d6b6de6` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h4_full_r128_3ep/lora_run0.pt` | 381516986 | `f631169df0f2806f1d66d8c77141e8a85aa7435a10c3d5705d37be477b8712d6` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h4_full_r128_3ep/probe_hn0_s0.pt` | 101002552 | `888412938c8db75b45c6817e84439c144fe3f1b69475d35265fd73b927b79884` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h4_full_r128_3ep/probe_hn0_s1.pt` | 101002552 | `b08ef0493d99d4466286d57fdcac44aafa47b31da161fcc79c79319cd31606e4` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h4_full_r128_3ep/probe_hn0_s2.pt` | 101002552 | `980acb49541715f0402f623a03b449b32dbac98d7ffdbb0afe2872e537eb4aa0` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h4_full_r128_3ep/probe_hn3_s0.pt` | 101002552 | `4ffebab10eaaec3c9a80bed68d1ed84d9aa8bb18b78732531d7c8ef92460c6c3` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h4_full_r128_3ep/probe_hn3_s1.pt` | 101002552 | `16b9e821b685ddb509268f3fbdb1f97138cb29a70c373d1d42cc6a3866c4c79a` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/h4_full_r128_3ep/probe_hn3_s2.pt` | 101002552 | `ec9e90a2750c8a1feccc4ee89b4de21095ea8a93805c32095cde9d7d29a8b4ac` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_mel4b_A/lora_run0.pt` | 449848186 | `bef44b2eb5808b62f1970e81698d3900eecdd1e536a3dfeed0ee7dd26c1741fe` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_mel4b_A/probe_hn0_s0.pt` | 100997304 | `3b1650d17c2064a028712e28ba285b98b91ae4e2519ae17135845db5c5024b92` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_mel4b_A/probe_hn0_s1.pt` | 100997304 | `34af6badf47afce30149f3ba8504116e3d9271daa762db19d3d932d9f78d1aa9` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_mel4b_A/probe_hn0_s2.pt` | 100997304 | `9fed6233fc4fafc494941cbd34db39c3b73f2b57ca2cafc38f07d59911660a40` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_mel4b_A/probe_hn3_s0.pt` | 100997304 | `4c1459f5c781a5f08c35b60a0fc9b3127b30d4e639b71ae5b6445091e3564c97` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_mel4b_A/probe_hn3_s1.pt` | 100997304 | `bf5867493e00aaf1ae38b10346be07f7e6aa6505bfa21d342f69f0ad77c51f25` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_mel4b_A/probe_hn3_s2.pt` | 100997304 | `7bec778b497c778c69d584e7a859755ea98c404ee6014375931244841a497fe7` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_mel4b_B/lora_run0.pt` | 449848186 | `f7e109df8f44d35fcee4063f862968c79bdd59238025278caa546e0037429244` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_mel4b_B/probe_hn0_s0.pt` | 100997304 | `3b1650d17c2064a028712e28ba285b98b91ae4e2519ae17135845db5c5024b92` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_mel4b_B/probe_hn0_s1.pt` | 100997304 | `34af6badf47afce30149f3ba8504116e3d9271daa762db19d3d932d9f78d1aa9` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_mel4b_B/probe_hn0_s2.pt` | 100997304 | `9fed6233fc4fafc494941cbd34db39c3b73f2b57ca2cafc38f07d59911660a40` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_mel4b_B/probe_hn3_s0.pt` | 100997304 | `4c1459f5c781a5f08c35b60a0fc9b3127b30d4e639b71ae5b6445091e3564c97` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_mel4b_B/probe_hn3_s1.pt` | 100997304 | `bf5867493e00aaf1ae38b10346be07f7e6aa6505bfa21d342f69f0ad77c51f25` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_mel4b_B/probe_hn3_s2.pt` | 100997304 | `7bec778b497c778c69d584e7a859755ea98c404ee6014375931244841a497fe7` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_mel4b_B/ref_lora.pt` | 871575074 | `d8b96ccbbe6152b6b2179825d7246edf3d5b8ccd45aefa161e9224c8fcbe208d` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc3b_B/lora_run0.pt` | 381516986 | `7ff7ef5423e9b593d2d808b4d59be76f1f883a072d47131c87fc0367811c6742` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc3b_B/probe_hn0_s0.pt` | 101002232 | `f623fecb6f0bd1acf5f98563062b5e6fa25c6f0be52fed05dbda8c24dd04a6bf` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc3b_B/probe_hn0_s1.pt` | 101002232 | `55ae7cf2fe901b6d561dde13403b1cd017299e2836a18f1af0d5d790e1cca090` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc3b_B/probe_hn0_s2.pt` | 101002232 | `f73c9555afab0ee1dc1db2b1b498e72b909d833a5927bf915c31629eae3d9392` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc3b_B/probe_hn3_s0.pt` | 101002232 | `76a39242bd8e01996694213b99e509265bbd8a9c7f7366c2d311802008ce9164` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc3b_B/probe_hn3_s1.pt` | 101002232 | `702d060f8830f15330457a92a8264cbe01a2d4fecec0e872373f8524a6cd0c93` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc3b_B/probe_hn3_s2.pt` | 101002232 | `56b27bac9f3aca134298fe47bd10e637a82a1d683a5f37a3b9c1bfc18d6b6de6` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc3b_B/ref_lora.pt` | 871575074 | `735497a4b7108501b666871c253107a780be07ee23130e686cbb0e8cfc4f469b` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc3b_C/lora_run0.pt` | 381516986 | `fe61cb3db4d5d84514c87a6c049ee147fc6b9ed067b6d872a4b66eca1325ff95` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc3b_C/probe_hn0_s0.pt` | 101002232 | `f623fecb6f0bd1acf5f98563062b5e6fa25c6f0be52fed05dbda8c24dd04a6bf` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc3b_C/probe_hn0_s1.pt` | 101002232 | `55ae7cf2fe901b6d561dde13403b1cd017299e2836a18f1af0d5d790e1cca090` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc3b_C/probe_hn0_s2.pt` | 101002232 | `f73c9555afab0ee1dc1db2b1b498e72b909d833a5927bf915c31629eae3d9392` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc3b_C/probe_hn3_s0.pt` | 101002232 | `76a39242bd8e01996694213b99e509265bbd8a9c7f7366c2d311802008ce9164` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc3b_C/probe_hn3_s1.pt` | 101002232 | `702d060f8830f15330457a92a8264cbe01a2d4fecec0e872373f8524a6cd0c93` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc3b_C/probe_hn3_s2.pt` | 101002232 | `56b27bac9f3aca134298fe47bd10e637a82a1d683a5f37a3b9c1bfc18d6b6de6` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc3b_C/ref0_lora.pt` | 871575418 | `2796b8f0ea1bd521af2b58dc8bab7b03d7f5d48a422b7120cffb835a2580c59c` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc3b_C/ref1_lora.pt` | 1073950138 | `d89b58ccbbd319729d439e535f75747002a2b1f93c1036d8bac540666b6ff827` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc7b_A/lora_run0.pt` | 612488250 | `254ab7068499b060177c29466e08b7f223b148f35f06ac717fc34fc9621c28fb` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc7b_A/probe_hn0_s0.pt` | 151451704 | `9b5275a1b5042d1280891aca58380cd94ca758dd98718dcb5252d7c75cfd93bc` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc7b_A/probe_hn0_s1.pt` | 151451704 | `2aa93dc4e34a99cfbbf9bf8639098804fecf00dd5e08065cd8366cff11375175` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc7b_A/probe_hn0_s2.pt` | 151451704 | `4f9c23f5a5af6e02b390635696f99334c39e35184db4049dd2269f4f7d3ea7c4` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc7b_A/probe_hn3_s0.pt` | 151451704 | `c188b89f070edebb111771b218d6afe32e3901dcf5635341775032d2eed64da7` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc7b_A/probe_hn3_s1.pt` | 151451704 | `1267e9b27c328cefe9528a92da2126f14893ddc138df5c0e6446f3a0d9310b02` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc7b_A/probe_hn3_s2.pt` | 151451704 | `9dd3ba22d9e3ffe3fd30029aa75b4f89ae87622eab8be24733cbf71a67db30ee` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc7b_B/lora_run0.pt` | 612488186 | `97fbdcb67b6177177dceefb9db46a014eba26c284adfadaf05ad07f91afc9323` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc7b_B/probe_hn0_s0.pt` | 151451704 | `9b5275a1b5042d1280891aca58380cd94ca758dd98718dcb5252d7c75cfd93bc` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc7b_B/probe_hn0_s1.pt` | 151451704 | `2aa93dc4e34a99cfbbf9bf8639098804fecf00dd5e08065cd8366cff11375175` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc7b_B/probe_hn0_s2.pt` | 151451704 | `4f9c23f5a5af6e02b390635696f99334c39e35184db4049dd2269f4f7d3ea7c4` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc7b_B/probe_hn3_s0.pt` | 151451704 | `c188b89f070edebb111771b218d6afe32e3901dcf5635341775032d2eed64da7` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc7b_B/probe_hn3_s1.pt` | 151451704 | `1267e9b27c328cefe9528a92da2126f14893ddc138df5c0e6446f3a0d9310b02` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_sc7b_B/probe_hn3_s2.pt` | 151451704 | `9dd3ba22d9e3ffe3fd30029aa75b4f89ae87622eab8be24733cbf71a67db30ee` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_A/lora_run0.pt` | 289488442 | `502a487c176835a1f26c900d253b4078c35f4e0232bf39c791f66abd2907fbcf` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_A/probe_hn0_s0.pt` | 67345912 | `ff514053041f624f13b82f5e9c158c844466db97af5c4582eb1a88a6f130dbe8` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_A/probe_hn0_s1.pt` | 67345912 | `4a64d8c58279c14a06dcdfe25d969877121cc43fb30ba04d1cce6290a65d3604` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_A/probe_hn0_s2.pt` | 67345912 | `1bfdab79b57778f540cc3ebc06f5da2c32fcc788746c9ea22b481b57c4415077` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_A/probe_hn3_s0.pt` | 67345912 | `0dac2c9c626a30a5063c43ee3257929df45a0325d6be55b97af513e003c3b776` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_A/probe_hn3_s1.pt` | 67345912 | `43f3061fc2201f6be896d3992faca0fea1df1932560dbb4d6b721beba3aa1d61` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_A/probe_hn3_s2.pt` | 67345912 | `9cbc73eef682ff4e94cb384c898a82da33ab8393a6aeda9e639ca269eac712e9` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_B/lora_run0.pt` | 289488442 | `b04ad168e72e2f3f5463786572e216b7d12f454befcdf43797e84ef859ac9476` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_B/probe_hn0_s0.pt` | 67345912 | `ff514053041f624f13b82f5e9c158c844466db97af5c4582eb1a88a6f130dbe8` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_B/probe_hn0_s1.pt` | 67345912 | `4a64d8c58279c14a06dcdfe25d969877121cc43fb30ba04d1cce6290a65d3604` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_B/probe_hn0_s2.pt` | 67345912 | `1bfdab79b57778f540cc3ebc06f5da2c32fcc788746c9ea22b481b57c4415077` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_B/probe_hn3_s0.pt` | 67345912 | `0dac2c9c626a30a5063c43ee3257929df45a0325d6be55b97af513e003c3b776` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_B/probe_hn3_s1.pt` | 67345912 | `43f3061fc2201f6be896d3992faca0fea1df1932560dbb4d6b721beba3aa1d61` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_B/probe_hn3_s2.pt` | 67345912 | `9cbc73eef682ff4e94cb384c898a82da33ab8393a6aeda9e639ca269eac712e9` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_B/ref_lora.pt` | 871575074 | `09c1fae14dabd9ab2817d1bf34338d193be177253f27060244460c4109d61293` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_C/lora_run0.pt` | 289488442 | `adb4a31813e362d8e2819aeb52a197bc661c0b496d0036a59b43f9d57a805525` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_C/probe_hn0_s0.pt` | 67345912 | `ff514053041f624f13b82f5e9c158c844466db97af5c4582eb1a88a6f130dbe8` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_C/probe_hn0_s1.pt` | 67345912 | `4a64d8c58279c14a06dcdfe25d969877121cc43fb30ba04d1cce6290a65d3604` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_C/probe_hn0_s2.pt` | 67345912 | `1bfdab79b57778f540cc3ebc06f5da2c32fcc788746c9ea22b481b57c4415077` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_C/probe_hn3_s0.pt` | 67345912 | `0dac2c9c626a30a5063c43ee3257929df45a0325d6be55b97af513e003c3b776` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_C/probe_hn3_s1.pt` | 67345912 | `43f3061fc2201f6be896d3992faca0fea1df1932560dbb4d6b721beba3aa1d61` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_C/probe_hn3_s2.pt` | 67345912 | `9cbc73eef682ff4e94cb384c898a82da33ab8393a6aeda9e639ca269eac712e9` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_C/ref0_lora.pt` | 871575418 | `9bf6945f32d1aff14cfe695f78e8232e68056abd1bc56d0ae81e703bc3a18aca` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/ckpt/m_smol17_C/ref1_lora.pt` | 1073950138 | `210a16871567d38159c923a5038f0a619424d4137e1e8ea46e8fb4c39af0d561` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/fse_clean.parquet` | 827943478 | `448a7adef29832eb92e19f62cbe5e94f69ba8f841ba3b5f5f25d2a39ea17a009` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/ds33_icse.pt` | 985562554 | `a9bc9f7106f2d104b659104ae5aa1b8d6a942e7ab5843282fb1365d562849724` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/ds67_d75.pt` | 479883298 | `3f42e0a7c250e151f0ec58e62e16f1c1fce314bb9d9bd619a0611c4f591faaa3` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/ds67_hn3.pt` | 319939154 | `327dcede990649e351ccaebeff19dd1834a8e7dae7768f56e3ece85953f103d9` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/ds67_icse.pt` | 319939386 | `b948bd3a5905e36fb9f63a0c27c32431b9900d8e91f264b42c8a9374cfc31e1b` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/ds67_len256.pt` | 319939850 | `511cc5a5431d63402eb7441bc0af56ef08fec03a926c84397cc9e21eabc5956d` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/ds67_lr1e4.pt` | 319939618 | `4cf584d6a5864174aa0a6d3cfae192242c4a4a61fc5628c894f3c93ba1941b31` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/ds67_nocomment.pt` | 319940610 | `78dac26240ac3ef2d2c2289886aa4810bb0108c388c503b25115d9de158ba50d` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/ds67_poolmid.pt` | 319940146 | `0d1324ec59ee764c05597433eda42de9e4469129afb7494625d764694377dd20` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/ds67_r128.pt` | 639755130 | `575a1034c1195afff9e66070c61eaa688a6ed40931ac158376172f480544a5a7` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/ds67_r16.pt` | 80077458 | `6e3804596e7ce0940e3a3e7a38e253a05e43c7d95589b600567c5d01edb1e130` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/ds67_randwin.pt` | 319940082 | `8b28ec6374c2f8d7b4e82e4210f0ce04ac6736016fe29c8b9c14cee80ba73788` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/ds67_seed1.pt` | 319939682 | `2d46d3a22b9653485961607bff16797cf3bff0c0de027a2d37548d11d2ea740e` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/ds67_seed2.pt` | 319939682 | `6dc7487a9819848db4289cb2a981a2270df59ae749c2db843b577978c76a3e24` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/ds67_ws.pt` | 319938410 | `c2a3259aedfec89ab123fcd6c7f8c17dde01386112fa76a47d31eaf34e1de553` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/q35_27_icse.pt` | 850141866 | `131bcadead4cd32b4752569844fa44b8e00942769bfe63aee465f0ddba4b2e1b` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/qw14_icse.pt` | 550674746 | `267e7355f5557c04d2149f9b92a5e6c7a44cece0465ca594e1f1f1cfa18e572d` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/sc15_icse.pt` | 508712570 | `a3b12d569460c8aa4e680162cd9451431219b5b2dfcf2d7a7618dc19ae81bf17` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_mel4b_d100b.pt` | 899658902 | `8610b60e5b40f840df47ae4acfb2e872055ad4c66b0e459b956ddf2d668342e4` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_mel4b_d100.pt` | 899658474 | `f416be7ff76a9755616aaddb6ac5880568a43091f896b7e0e7302be5c7673e3d` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_mel4b_d75.pt` | 659759534 | `9cc3d1db25f53cb9ff94afbd08552818978428cc90bec835103906fd25c45cb4` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_mel4b_tail.pt` | 449848610 | `57a124ba68dc8a692f7bf4059336ce52011ea28453c1c1d44ea8b7694e7e30a3` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc3b_d100_e5.pt` | 762996698 | `838186bd4d9eb2dfa4a2d5cb7f742f8e0f1adb35870a5244983485f63d663f77` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc3b_d100_l1024.pt` | 762997610 | `7aefa5231e6d7767cd73f896f8dda3ca5e0326c933ba9a4e050de3e007ceb48c` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc3b_d100_l1024r.pt` | 762997978 | `ad4941658b2f23f704e1406469a00789f77c9048c7c15bee096e19c290f86317` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc3b_d100_lr1e4.pt` | 762997610 | `20b454326f5f86bccdee7dcedef6d9bbf78f12a7c649c3c2163ccc5e9cd49319` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc3b_d100.pt` | 762995402 | `df4786ead519a06fc763a48f1c13ecaf9eec698f2fe6242568e830c20bacd57d` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc3b_d100_r256.pt` | 1525836922 | `2670dc31c6f990af6dcc30c06c10404b5c60a685bf3b455f7beb81c941b51dc7` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc3b_d100_tail.pt` | 762997242 | `08e8679d713c621c644627910d920bc77fcefe4b85e008a1e862ef5aa99e8db7` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc3b_d100_vf0.pt` | 762996874 | `4f1180d51b92eab557a4d41bdf7076b5419a7fd970f3b1d76d36caebd33f7e80` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc3b_d100_vf1.pt` | 762996874 | `0a429ffb3d14e413e19c9735d689273a94a74b3646797e954728ffb22a2e9a06` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc3b_d75.pt` | 559539994 | `100ee38c840a8bcc3b59177aaaec05b7ef178aece170f62f6c75f14099cfbe80` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc3b_l1024.pt` | 381517226 | `c9e5027b3339bcac0d706c605ec969db68bbd13463b04efbc7d9f9f04579af56` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc3b_ps10.pt` | 381517102 | `35eeab27bc0b8a43dd11d42032f1547669bb91c90cfde8458ee98afaed7f575d` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc7b_d100.pt` | 1224919506 | `3dd97ae946a62af9e8477d4f219a3cef4118ec091be238707892557e0f87ef5b` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc7b_d75b.pt` | 918703922 | `c75399033beb62f7d445dd5208b0245f17facc3afcdff406e424214bb866a942` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc7b_d75.pt` | 918703626 | `b11fd5b8d134fbc63ad7889eb9886097b709dcfed6ecba029f4904289505e382` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc7b_e5b.pt` | 612488330 | `f8a8de8715f5ca3a860aeaacd2d704691b9b4f0b4ea51b4ce9dd17dd6677541a` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc7b_e5.pt` | 612488130 | `48c8d3390725e193a5ce9edf9f7b13ba3535184171c06686ccd42e7414752221` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc7b_l1024b.pt` | 612488738 | `575d50631d0d3a7f76adcdb20a5d85352861aaccf69e0c4c26fd5cab62c2a19b` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc7b_l1024.pt` | 612488538 | `b3e0c4c8f050557387a927d41537d996ec769cef97450e880ca9932d6d124a18` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc7b_ps10b.pt` | 612488538 | `11c68c558c74a90a84cf2365553728f4d56ad24f556e440c06819bb3d516b94c` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc7b_vf0b.pt` | 612488338 | `34a6a879953c981945916ea5047f882901beb583840d7fb973df8a6c7de7e11e` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_sc7b_vf1b.pt` | 612488338 | `6e3cafd09d47a183a174067c50dffcf784cb5ee2bb6fca845b9130a1c549fc0a` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t2_smol17_d100.pt` | 578951218 | `e40d6680f0a44dd6a30db4f277241cb2c3779ed3cea624573bf7e103ef7517f6` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t3_mel4b_kd60.pt` | 449848930 | `4031bf611dbb50cdb99a3cdff429fd4e77998b3f26081ebc7e4ad7761c53a162` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t3_sc3b_d100_kd20.pt` | 762997370 | `f5bdf0e46656f55a0884260f1a75562716235c95802157b195a84ce2dfff3bab` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t3_sc3b_d100_kd60.pt` | 762997562 | `2a119b481c310ebad5da2cb54812fc53b0084aab8902cdc7629f15b471292b77` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t3_sc7b_kd60.pt` | 612488658 | `556f7f39011f6881389eb7307be3e663063d697d218044860d00fa48c152c037` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s2r/x/t3_smol17_kd60.pt` | 289489194 | `12a9535607d8a465d3ad679a80f2cf764ff4d1cb82aa84ebcc9cef59eed75385` | OUR research checkpoint / features; local only |
| `KEEP_research/for_research/models/s4/teach_60000.parquet` | 72843791 | `62e45a88bf336ff06b8e5718edee4518fc33ffd4ae03bb83bd19544d80cede38` | OUR research checkpoint / features; local only |
| `pc_starter_blobs/6186d9159f3a12d0ceee7ec26794546da7f577dcd2b9c8693e81e5ecfa1a22a2` | 237437554 | `6186d9159f3a12d0ceee7ec26794546da7f577dcd2b9c8693e81e5ecfa1a22a2` | organisers' starter-kit blob (file name is its sha256); re-downloadable |
| `pc_starter_blobs/7188d322ae797c2bca265d48e78d5f1c81edd057f4cd3c52aad290c85f41e37c` | 65767778 | `7188d322ae797c2bca265d48e78d5f1c81edd057f4cd3c52aad290c85f41e37c` | organisers' starter-kit blob (file name is its sha256); re-downloadable |
| `pc_starter_blobs/e050793e54358013cb36fae58970540b26aee8603a4e179d460ba87d117f8f12` | 3711869328 | `e050793e54358013cb36fae58970540b26aee8603a4e179d460ba87d117f8f12` | organisers' starter-kit blob (file name is its sha256); re-downloadable |
