Please refer to [CAT-Net official repository](https://github.com/mjkwon2021/CAT-Net) to download pre-trained weights.

It should include two files:
- `hrnetv2_w48_imagenet_pretrained.pth`
- `DCT_djpeg.pth.tar`

After `benco init model_zoo`, set both paths in `configs/CAT_full.yaml` to your local weight files.
```yaml
  PRETRAINED_RGB: "<your own path>/hrnetv2_w48_imagenet_pretrained.pth"
  PRETRAINED_DCT: "<your own path>/DCT_djpeg.pth.tar"
```
