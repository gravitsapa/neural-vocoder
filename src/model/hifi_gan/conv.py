import torch
import torch.nn as nn
from torch.nn.utils import weight_norm


def conv1d_same_padding(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    use_weight_norm: bool,
):
    conv = nn.Conv1d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        stride=1,
        dilation=1,
        padding='same',
    )
    
    if use_weight_norm:
        conv = weight_norm(conv)

    return conv


def inner_conv1d_same_padding(
    channels: int,
    kernel_size: int,
    dilation: int,
    use_weight_norm: bool,
):
    padding = (kernel_size*dilation - dilation) // 2
    conv = nn.Conv1d(
        in_channels=channels,
        out_channels=channels,
        kernel_size=kernel_size,
        stride=1,
        dilation=dilation,
        padding=padding,
    )

    if use_weight_norm:
        conv = weight_norm(conv)

    return conv
