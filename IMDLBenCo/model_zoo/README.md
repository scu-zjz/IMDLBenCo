# IMDLBenCo model zoo

Each model's folder contains a `README.md` with setup or checkpoint instructions.
Run `benco init model_zoo` in your project directory to copy these guides into
`model_zoo/<model>/README.md`. Open `model_zoo/README.md` for the full list.
The command also creates `runs/` and `configs/`. Download weights separately.

## Featured models

- [APSC-Net](./apsc_net/README.md) (CVPR 2024): pure-PyTorch inference
  adapter with official-checkpoint compatibility.
- [HiFi-Net](./hifi_net/README.md) (CVPR 2023): HRNet-based forgery manipulation localization
  model with training and testing scripts for Protocol-MVSS.
