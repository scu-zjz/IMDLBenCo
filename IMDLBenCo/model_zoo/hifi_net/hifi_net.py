# ------------------------------------------------------------------------------
# HiFi-Net: Hierarchical Fine-Grained Image Forgery Detection and Localization
# Copyright (c) 2023 Xiao Guo. Licensed under the MIT License.
# https://github.com/CHELSEA234/HiFi_IFDL
# ------------------------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F

from .seg_hrnet_config import get_hrnet_cfg
from .seg_hrnet import get_seg_model
from .localization_head import HiFiLocalizationHead

from IMDLBenCo.registry import MODELS


def str2bool(value):
    if isinstance(value, bool):
        return value
    if str(value).lower() in ('1', 'true', 'yes', 'y', 'on'):
        return True
    if str(value).lower() in ('0', 'false', 'no', 'n', 'off'):
        return False
    raise ValueError('Expected a boolean value, got {!r}'.format(value))


@MODELS.register_module()
class HiFi_Net(nn.Module):
    def __init__(self,
                 hrnet_pretrain_path: str = None,
                 freq_stem: str2bool = True,
                 decoder_size: int = 0,
                 ):
        super(HiFi_Net, self).__init__()
        self.decoder_size = int(decoder_size)
        self.FENet = get_seg_model(get_hrnet_cfg(hrnet_pretrain_path, str2bool(freq_stem)))
        self.SegNet = HiFiLocalizationHead(in_channels=self.FENet.out_channels)
        self.register_buffer('pixel_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('pixel_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    @staticmethod
    def _resize_mask(mask, size):
        if tuple(mask.shape[-2:]) == tuple(size):
            return mask
        return F.interpolate(mask, size=size, mode='bicubic', align_corners=False, antialias=True)

    def generate_4masks(self, mask, size):
        h, w = size
        mask = self._resize_mask(mask.float(), (h, w))
        masks = [mask]
        for scale in (2, 4, 8):
            masks.append(self._resize_mask(mask, (h // scale, w // scale)))
        return [(m > 0.5).float() for m in masks]

    @staticmethod
    def class_balance(mask):
        balance = torch.ones_like(mask)
        num_pos = (mask == 1).sum()
        if num_pos:
            num_neg = (mask == 0).sum()
            balance[mask == 1] = 0.5 / (num_pos.to(torch.float) / mask.numel())
            balance[mask == 0] = 0.5 / (num_neg.to(torch.float) / mask.numel())
        return balance

    def forward_features(self, image):
        height, width = image.shape[-2:]
        size = (height, width) if self.decoder_size <= 0 else (self.decoder_size, self.decoder_size)
        if size[0] % 8 or size[1] % 8:
            raise ValueError('HiFi-Net needs an input size divisible by 8, got {}'.format(tuple(size)))
        x = image * self.pixel_std + self.pixel_mean
        if tuple(size) != (height, width):
            x = F.interpolate(x, size=size, mode='bilinear', align_corners=False)
        feat = self.FENet(x)
        return self.SegNet(feat, size)

    def forward(self, image, mask, label, *args, **kwargs):
        pred_full, pred_d2, pred_d4, pred_d8 = self.forward_features(image)
        size = pred_full.shape[-2:]

        with torch.autocast(device_type=image.device.type, enabled=False):
            preds = [pred_full.float(), pred_d2.float(), pred_d4.float(), pred_d8.float()]
            gts = self.generate_4masks(mask, size)
            losses = []
            for pred, gt in zip(preds, gts):
                bce = F.binary_cross_entropy(pred, gt, reduction='none')
                losses.append(torch.mean(bce * self.class_balance(gt)))
            combined_loss = losses[0] + losses[1] + losses[2] + losses[3]

        pred_mask = pred_full
        if tuple(size) != tuple(image.shape[-2:]):
            pred_mask = F.interpolate(pred_mask, size=image.shape[-2:], mode='bilinear', align_corners=False)

        output_dict = {
            "backward_loss": combined_loss,
            "pred_mask": pred_mask,
            "pred_label": None,
            "visual_loss": {
                "mask_loss": losses[0],
                "mask_loss_1_2": losses[1],
                "mask_loss_1_4": losses[2],
                "mask_loss_1_8": losses[3],
                "combined_loss": combined_loss,
            },
            "visual_image": {
                "pred_mask": pred_mask,
            }
        }
        return output_dict
