import torch
import torch.nn as nn
from torch.nn.utils import weight_norm

def upsample(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    upsample_rate: int,
    use_weight_norm: bool,
):
    conv = nn.ConvTranspose1d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        stride=upsample_rate,
        padding=(kernel_size - upsample_rate) // 2,
    )

    if use_weight_norm:
        conv = weight_norm(conv)

    return conv
