# IMDLBenCo model zoo

Each model's folder contains a `README.md` with setup or checkpoint instructions.
Run `benco init model_zoo` in your project directory to copy these guides into
`model_zoo/<model>/README.md`. Open `model_zoo/README.md` for the full list.
The command also creates `runs/` and `configs/`. Download weights separately.

## Running a demo

Run scripts from the directory where you ran `benco init model_zoo`. Replace
`<your own path>` in the selected script and the JSON or YAML files it uses.
Keep the quotes around shell paths. You can store data and weights anywhere.
Relative paths in the scripts and configuration files start at the project root.

For example, edit `runs/demo_test_hifi_net.sh` and `test_datasets.json`, then run
`bash runs/demo_test_hifi_net.sh`. Set `--checkpoint_path` to a directory of
`checkpoint-<epoch>.pth` files for `test.py`. For `test_robust.py` and
`test_save_images.py`, pass one checkpoint file and a single dataset directory
or JSON list of image and mask pairs.

## Featured models

- [APSC-Net](./apsc_net/README.md) (CVPR 2024): pure-PyTorch inference
  adapter with official-checkpoint compatibility.
- [HiFi-Net](./hifi_net/README.md) (CVPR 2023): HRNet-based forgery manipulation localization
  model with training and testing scripts for Protocol-MVSS.
