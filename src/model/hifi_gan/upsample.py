import torch
import torch.nn as nn


def upsample(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    upsample_rate: int,
):
    nn.ConvTranspose1d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        dilation=upsample_rate,
        padding=(kernel_size - upsample_rate) // 2,
    )
