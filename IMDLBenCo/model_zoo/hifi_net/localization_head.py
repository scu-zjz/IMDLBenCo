# ------------------------------------------------------------------------------
# HiFi-Net: Hierarchical Fine-Grained Image Forgery Detection and Localization
# Copyright (c) 2023 Xiao Guo. Licensed under the MIT License.
# https://github.com/CHELSEA234/HiFi_IFDL
# ------------------------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F


class NonLocalMask(nn.Module):
    def __init__(self, in_channels, reduce_scale):
        super(NonLocalMask, self).__init__()
        self.r = reduce_scale
        self.ic = in_channels * self.r * self.r
        self.mc = self.ic

        self.g = nn.Conv2d(in_channels=self.ic, out_channels=self.ic,
                           kernel_size=1, stride=1, padding=0)
        self.theta = nn.Conv2d(in_channels=self.ic, out_channels=self.mc,
                               kernel_size=1, stride=1, padding=0)
        self.phi = nn.Conv2d(in_channels=self.ic, out_channels=self.mc,
                             kernel_size=1, stride=1, padding=0)
        self.W_s = nn.Conv2d(in_channels=in_channels, out_channels=in_channels,
                             kernel_size=1, stride=1, padding=0)
        self.gamma_s = nn.Parameter(torch.ones(1))

        self.conv_1 = nn.Conv2d(in_channels=in_channels, out_channels=18,
                                kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.conv_2 = nn.Conv2d(in_channels=18, out_channels=1,
                                kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            b, c, h, w = x.shape
            x1 = x.reshape(b, self.ic, h // self.r, w // self.r)

            g_x = self.g(x1).view(b, self.ic, -1).permute(0, 2, 1)
            theta_x = self.theta(x1).view(b, self.mc, -1).permute(0, 2, 1)
            phi_x = self.phi(x1).view(b, self.mc, -1)

            f_s = torch.matmul(theta_x, phi_x)
            f_s_div = F.softmax(f_s, dim=-1)

            y_s = torch.matmul(f_s_div, g_x)
            y_s = y_s.permute(0, 2, 1).contiguous().view(b, c, h, w)

            mask_feat = x + self.gamma_s * self.W_s(y_s)
        mask_feat = self.conv_1(mask_feat)
        mask_feat = self.relu(mask_feat)
        mask_logit = self.conv_2(mask_feat)
        return torch.sigmoid(mask_logit)


class SideMaskHead(nn.Module):
    def __init__(self, in_channels=64):
        super(SideMaskHead, self).__init__()
        self.conv_1 = nn.Conv2d(in_channels, 18, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.conv_2 = nn.Conv2d(18, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        return torch.sigmoid(self.conv_2(self.relu(self.conv_1(x))))


def _smooth(in_channels, clip_dim):
    return nn.Sequential(
        nn.Conv2d(in_channels, clip_dim, kernel_size=(1, 1), stride=(1, 1)),
        nn.Conv2d(clip_dim, clip_dim, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    )


def _fpn_block(clip_dim):
    return nn.Sequential(
        nn.Conv2d(clip_dim, clip_dim, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False),
        nn.BatchNorm2d(clip_dim),
        nn.ReLU(),
    )


class FPNLoc(nn.Module):
    def __init__(self, in_channels=(18, 36, 72, 144), clip_dim=64):
        super(FPNLoc, self).__init__()
        feat1_num, feat2_num, feat3_num, feat4_num = in_channels
        self.smooth_s4 = _smooth(feat4_num, clip_dim)
        self.smooth_s3 = _smooth(feat3_num, clip_dim)
        self.smooth_s2 = _smooth(feat2_num, clip_dim)
        self.smooth_s1 = _smooth(feat1_num, clip_dim)
        self.fpn1 = _fpn_block(clip_dim)
        self.fpn2 = _fpn_block(clip_dim)
        self.fpn3 = _fpn_block(clip_dim)
        self.fpn4 = _fpn_block(clip_dim)
        self.upsample = nn.Upsample(scale_factor=2)


class HiFiLocalizationHead(nn.Module):
    def __init__(self, in_channels=(18, 36, 72, 144), feat_dim=64, reduce_scale=4):
        super(HiFiLocalizationHead, self).__init__()
        self.reduce_scale = reduce_scale
        self.FPN_LOC = FPNLoc(in_channels, feat_dim)
        self.getmask = NonLocalMask(feat_dim, reduce_scale)
        self.side_d8 = SideMaskHead(feat_dim)
        self.side_d4 = SideMaskHead(feat_dim)
        self.side_d2 = SideMaskHead(feat_dim)

    def forward(self, feat, out_size):
        h, w = out_size
        s1, s2, s3, s4 = feat
        s1 = F.interpolate(s1, size=(h, w), mode='bilinear', align_corners=True)
        s2 = F.interpolate(s2, size=(h // 2, w // 2), mode='bilinear', align_corners=True)
        s3 = F.interpolate(s3, size=(h // 4, w // 4), mode='bilinear', align_corners=True)
        s4 = F.interpolate(s4, size=(h // 8, w // 8), mode='bilinear', align_corners=True)

        fpn = self.FPN_LOC
        f4 = fpn.fpn4(fpn.smooth_s4(s4))
        f3 = fpn.fpn3(fpn.smooth_s3(s3) + fpn.upsample(f4))
        f2 = fpn.fpn2(fpn.smooth_s2(s2) + fpn.upsample(f3))
        f1 = fpn.fpn1(fpn.smooth_s1(s1) + fpn.upsample(f2))

        mask = self.getmask(f1)
        return mask, self.side_d2(f2), self.side_d4(f3), self.side_d8(f4)
