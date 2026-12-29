# HiFi-Net

HiFi-Net (CVPR 2023). Official code: [HiFi_IFDL](https://github.com/CHELSEA234/HiFi_IFDL). This implementation is adapted to the IMDLBenCo protocol, with the hierarchical classification branch removed. The frequency stem is implemented but disabled by default; enable it with `--freq_stem True`. More details can be found in this link [PR description](https://github.com/scu-zjz/IMDLBenCo/pull/138).

## Results

Pixel-level F1, last checkpoint (epoch 199), input size 256.

| Protocol | Freq stem | COVERAGE | Columbia | NIST16 | CASIAv1 | IMD2020 | Average |
|---|---|---:|---:|---:|---:|---:|---:|
| MVSS | off | 0.280 | 0.536 | 0.229 | 0.467 | 0.321 | 0.366 |
| MVSS | on | 0.325 | 0.650 | 0.257 | 0.422 | 0.346 | 0.400 |
| CAT | off | 0.457 | 0.808 | 0.356 | 0.553 | - | 0.544 |
| CAT | on | 0.404 | 0.828 | 0.359 | 0.508 | - | 0.525 |

## Weights

- ImageNet initialization: [hrnet_w18_small_v2.pth](https://github.com/CHELSEA234/HiFi_IFDL/blob/main/models/hrnet_w18_small_v2.pth)

| Protocol | Freq stem | Checkpoint | SHA-256 | Training log |
|---|---|---|---|---|
| MVSS | off | [hifi_net_protocol_mvss-199.pth](https://drive.google.com/file/d/1LFwlTkbEG3F0e4O_xSR1YVCkAqpgVAEL/view) | `fcffabb38c5dd2f5ab94bb45bec3ecaea8a6c9c52ee2092780b2db43db50f1e0` | [log](https://drive.google.com/file/d/1kPcmqnCLwIhEwof2Qou-vCQtMpQfyovC/view) |
| CAT | off | [hifi_net_protocol_cat-199.pth](https://drive.google.com/file/d/1EEWlgGc-5P2p-EqgjfzLrcffCxN4h38i/view) | `33622ef43e1d26d51b1bdd79cf5ab9eeb2396c3b97b0c402ccc4735f05239b8b` | [log](https://drive.google.com/file/d/1HCc6pMsmhR4ZqWY9IUjbgr5tE1anIvWz/view) |
| MVSS | on | [hifi_net_protocol_mvss_freq-199.pth](https://drive.google.com/file/d/1m5IP_1Qzm5Qo8uI7e0bXe2zZ5NEyQAt0/view) | `737eb93ae11856a131323e3bbcb5bccbe48331abae013c6a623d3824ce190ebe` | [log](https://drive.google.com/file/d/1hjb918hm3eflMShbumYvCiSgHJpG9Lof/view) |
| CAT | on | [hifi_net_protocol_cat_freq-199.pth](https://drive.google.com/file/d/1Syzzy2SonHcGlh8CG5tbjiaimA8T4mcn/view) | `097595cd2f6579fa81a47c997f398398d00028690703f6f9bb296f0cc288dee7` | [log](https://drive.google.com/file/d/1ZV2McwYKY9Vf6WFIOfp0w-o4-9nW7Orq/view) |

## Usage

After `benco init model_zoo`, edit `runs/demo_train_hifi_net.sh` and `runs/demo_test_hifi_net.sh` in your project directory. Add `--freq_stem True` for the frequency-stem variant.
