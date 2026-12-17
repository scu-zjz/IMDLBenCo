# HiFi-Net

This directory provides an IMDLBenCo adapter for the localization branch of HiFi-Net:

> Guo et al., *Hierarchical Fine-Grained Image Forgery Detection and Localization*, CVPR 2023.
>
> Guo et al., *Language-guided Hierarchical Fine-grained Image Forgery Detection and Localization*, IJCV 2024.

- Official code: <https://github.com/CHELSEA234/HiFi_IFDL>
- License of the official code: MIT

## Model

The model is registered as `HiFi_Net`:

- Backbone: HRNet-W18-small-v2 with the HiFi-Net frequency stem (multi-scale Laplacian branch), initialized from ImageNet weights.
- Decoder: FPN localization head with the non-local mask head, plus three side mask heads at 1/2, 1/4 and 1/8 of the decoder resolution.
- Loss: class-balanced binary cross-entropy on the full-resolution mask and on the three side masks (summed).
- Inputs: IMDLBenCo's ImageNet-normalized images. The adapter maps them back to `[0, 1]`, which is the input range of the official implementation.

`forward` returns the standard IMDLBenCo keys:

- `backward_loss`
- `pred_mask`, shaped `[B, 1, H, W]`, probabilities in `[0, 1]`, same size as the input
- `pred_label`: `None` (localization only; use `pred_mask` for pixel-level metrics)
- `visual_loss`
- `visual_image`

## Arguments

| Argument | Default | Description |
|---|---|---|
| `--hrnet_pretrain_path` | `None` | ImageNet HRNet-W18-small-v2 weights, `models/hrnet_w18_small_v2.pth` in the official repository. Required for training; not needed for testing a trained checkpoint. |
| `--freq_stem` | `True` | Use the frequency stem. `--freq_stem False` builds the plain HRNet stem. |
| `--decoder_size` | `0` | `0` runs the network at the input resolution (e.g. 512 x 512 with `--image_size 512`). A positive value resizes the input to `decoder_size x decoder_size` inside the model and upsamples the prediction back to the input size. Must be divisible by 8. |

The non-local mask head attends over all positions at 1/4 of the decoder resolution. At 512 x 512 this is a 16384 x 16384 attention map, so training at the native 512 resolution uses about 9.2 GB of GPU memory with a batch size of 1 per GPU (FP32). With `--decoder_size 256`, a batch size of 4 per GPU uses about 6.4 GB.

The non-local head always runs in FP32, also under AMP. The provided scripts use `--if_not_amp`, as for PSCC-Net.

## Pretrained weights

- ImageNet initialization: `models/hrnet_w18_small_v2.pth` from <https://github.com/CHELSEA234/HiFi_IFDL>
- HiFi-Net trained with IMDLBenCo Protocol-MVSS: [link to be added]()

## Usage

Training (Protocol-MVSS, CASIA v2) and testing scripts are provided in `runs/demo_train_hifi_net.sh` and `runs/demo_test_hifi_net.sh` after `benco init model_zoo`.

```python
from IMDLBenCo.model_zoo import HiFi_Net

model = HiFi_Net(hrnet_pretrain_path="./hrnet_w18_small_v2.pth")
```

## Citation

```bibtex
@inproceedings{hifi_net,
  author = { Xiao Guo and Xiaohong Liu and Zhiyuan Ren and Steven Grosz and Iacopo Masi and Xiaoming Liu },
  title = { Hierarchical Fine-Grained Image Forgery Detection and Localization },
  booktitle = { CVPR },
  year = { 2023 },
}

@inproceedings{ hifi_net_plus,
  author = { Xiao Guo and Xiaohong Liu and Iacopo Masi and Xiaoming Liu },
  title = { Language-guided Hierarchical Fine-grained Image Forgery Detection and Localization },
  booktitle = { IJCV },
  year = { 2024 },
}
```
