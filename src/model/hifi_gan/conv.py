from collections.abc import Callable

import torch
import torch.nn as nn
from torch.nn.utils import weight_norm

WeightInitializer = Callable[[torch.Tensor], torch.Tensor | None]


def prepare_conv(
    conv: nn.Conv1d | nn.ConvTranspose1d,
    use_weight_norm: bool,
    init_weight: WeightInitializer | None,
):
    if init_weight is not None:
        with torch.no_grad():
            init_weight(conv.weight)
    return weight_norm(conv) if use_weight_norm else conv


def conv1d_same_padding(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    use_weight_norm: bool,
    init_weight: WeightInitializer | None = None,
):
    conv = nn.Conv1d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        stride=1,
        dilation=1,
        padding='same',
    )
    
    return prepare_conv(conv, use_weight_norm, init_weight)


def inner_conv1d_same_padding(
    channels: int,
    kernel_size: int,
    dilation: int,
    use_weight_norm: bool,
    init_weight: WeightInitializer | None = None,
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

    return prepare_conv(conv, use_weight_norm, init_weight)
