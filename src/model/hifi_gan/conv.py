from collections.abc import Callable
from typing import Literal

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm, weight_norm

WeightInitializer = Callable[[torch.Tensor], torch.Tensor | None]
ConvNormalization = Literal["weight_norm", "spectral_norm"] | None


def prepare_conv(
    conv: nn.Conv1d | nn.Conv2d | nn.ConvTranspose1d,
    normalization: ConvNormalization,
    init_weight: WeightInitializer | None,
):
    if init_weight is not None:
        with torch.no_grad():
            init_weight(conv.weight)
    if normalization is None:
        return conv
    if normalization == "weight_norm":
        return weight_norm(conv)
    if normalization == "spectral_norm":
        return spectral_norm(conv)
    raise ValueError(f"Unknown convolution normalization: {normalization!r}")


def conv2d_by_1st_dim(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int,
    normalization: ConvNormalization,
    init_weight: WeightInitializer | None = None,
):
    padding = kernel_size // 2
    conv = nn.Conv2d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=(kernel_size, 1),
        stride=(stride, 1),
        padding=(padding, 0),
    )

    return prepare_conv(conv, normalization, init_weight)


def conv1d_same_padding(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    normalization: ConvNormalization,
    stride: int=1,
    groups: int=1,
    init_weight: WeightInitializer | None = None,
):
    conv = nn.Conv1d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        stride=stride,
        dilation=1,
        groups=groups,
        padding="same" if stride == 1 else kernel_size // 2,
    )
    
    return prepare_conv(conv, normalization, init_weight)


def inner_conv1d_same_padding(
    channels: int,
    kernel_size: int,
    dilation: int,
    normalization: ConvNormalization,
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

    return prepare_conv(conv, normalization, init_weight)
