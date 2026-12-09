import torch.nn as nn

from src.model.hifi_gan.conv import WeightInitializer, prepare_conv

def upsample(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    upsample_rate: int,
    use_weight_norm: bool,
    init_weight: WeightInitializer | None = None,
):
    conv = nn.ConvTranspose1d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        stride=upsample_rate,
        padding=(kernel_size - upsample_rate) // 2,
    )

    return prepare_conv(conv, use_weight_norm, init_weight)
