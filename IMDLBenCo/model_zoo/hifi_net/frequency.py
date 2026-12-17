# ------------------------------------------------------------------------------
# HiFi-Net: Hierarchical Fine-Grained Image Forgery Detection and Localization
# Copyright (c) 2023 Xiao Guo. Licensed under the MIT License.
# https://github.com/CHELSEA234/HiFi_IFDL
# ------------------------------------------------------------------------------

import math
import numbers

import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianSmoothing(nn.Module):
    def __init__(self, channels, kernel_size, sigma, dim=2):
        super(GaussianSmoothing, self).__init__()
        if isinstance(kernel_size, numbers.Number):
            kernel_size = [kernel_size] * dim
        if isinstance(sigma, numbers.Number):
            sigma = [sigma] * dim

        kernel = 1
        meshgrids = torch.meshgrid(
            [torch.arange(size, dtype=torch.float32) for size in kernel_size],
            indexing='ij'
        )
        for size, std, mgrid in zip(kernel_size, sigma, meshgrids):
            mean = (size - 1) / 2
            kernel *= 1 / (std * math.sqrt(2 * math.pi)) * \
                torch.exp(-((mgrid - mean) / std) ** 2 / 2)
        kernel = kernel / torch.sum(kernel)

        kernel = kernel.view(1, 1, *kernel.size())
        kernel = kernel.repeat(channels, *[1] * (kernel.dim() - 1))
        self.register_buffer('weight', kernel)
        self.groups = channels

        if dim == 1:
            self.conv = F.conv1d
        elif dim == 2:
            self.conv = F.conv2d
        elif dim == 3:
            self.conv = F.conv3d
        else:
            raise RuntimeError(
                'Only 1, 2 and 3 dimensions are supported. Received {}.'.format(dim)
            )

    def forward(self, input):
        return self.conv(input, weight=self.weight, groups=self.groups)


class LaPlacianMs(nn.Module):
    def __init__(self, in_c, gauss_ker_size=3, scale=[2], drop_rate=0.2):
        super(LaPlacianMs, self).__init__()
        self.scale = scale
        self.gauss_ker_size = gauss_ker_size
        self.smoothing = nn.ModuleDict()
        for s in self.scale:
            self.smoothing['scale-' + str(s)] = GaussianSmoothing(in_c, self.gauss_ker_size, s)
        self.conv_1x1 = nn.Sequential(
            nn.Conv2d(in_c * len(scale), in_c, kernel_size=1, stride=1, bias=False, groups=1),
            nn.BatchNorm2d(in_c),
            nn.ReLU(inplace=True),
            nn.Dropout(p=drop_rate)
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.constant_(m.bias, 0)

    def down(self, x, s):
        return F.interpolate(x, scale_factor=s, mode='bilinear', align_corners=False)

    def up(self, x, size):
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)

    def forward(self, x):
        for i, s in enumerate(self.scale):
            sm = self.smoothing['scale-' + str(s)](x)
            sm = self.down(sm, 1 / s)
            sm = self.up(sm, (x.shape[2], x.shape[3]))
            if i == 0:
                diff = x - sm
            else:
                diff = torch.cat((diff, x - sm), dim=1)
        return self.conv_1x1(diff)
