# ------------------------------------------------------------------------------
# Copyright (c) Microsoft
# Licensed under the MIT License.
# Written by Ke Sun (sunk@mail.ustc.edu.cn)
# Adapted for HiFi-Net (https://github.com/CHELSEA234/HiFi_IFDL)
# ------------------------------------------------------------------------------

import copy

HRNET_W18_SMALL_V2 = {
    'PRETRAINED': None,
    'FREQ_STEM': False,
    'STAGE1': {
        'NUM_MODULES': 1,
        'NUM_BRANCHES': 1,
        'NUM_BLOCKS': [2],
        'NUM_CHANNELS': [64],
        'BLOCK': 'BOTTLENECK',
        'FUSE_METHOD': 'SUM',
    },
    'STAGE2': {
        'NUM_MODULES': 1,
        'NUM_BRANCHES': 4,
        'NUM_BLOCKS': [2, 2, 2, 2],
        'NUM_CHANNELS': [18, 36, 72, 144],
        'BLOCK': 'BASIC',
        'FUSE_METHOD': 'SUM',
    },
    'STAGE3': {
        'NUM_MODULES': 1,
        'NUM_BRANCHES': 4,
        'NUM_BLOCKS': [2, 2, 2, 2],
        'NUM_CHANNELS': [18, 36, 72, 144],
        'BLOCK': 'BASIC',
        'FUSE_METHOD': 'SUM',
    },
    'STAGE4': {
        'NUM_MODULES': 1,
        'NUM_BRANCHES': 4,
        'NUM_BLOCKS': [2, 2, 2, 2],
        'NUM_CHANNELS': [18, 36, 72, 144],
        'BLOCK': 'BASIC',
        'FUSE_METHOD': 'SUM',
    },
}


def get_hrnet_cfg(pretrain_path=None, freq_stem=False):
    cfg = copy.deepcopy(HRNET_W18_SMALL_V2)
    cfg['PRETRAINED'] = pretrain_path
    cfg['FREQ_STEM'] = freq_stem
    return cfg
