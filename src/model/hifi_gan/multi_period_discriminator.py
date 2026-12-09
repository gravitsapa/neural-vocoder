import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.hifi_gan.conv import conv2d_by_1st_dim
from src.model.common import ModuleFactory


class PeriodDiscriminator(nn.Module):
    def __init__(
        self,
        period: int,
        kernel_size: int,
        stride: int,
        channels_tuple: tuple[int, ...],
        nonlinearity: ModuleFactory,
        use_spectral_norm: bool,
    ):
        super().__init__()

        self.period = period
        normalization = "spectral_norm" if use_spectral_norm else "weight_norm"

        in_channels_tuple = (1,) + channels_tuple[:-1]

        self.convs = nn.ModuleList(
            nn.Sequential(
                conv2d_by_1st_dim(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=stride if i != len(channels_tuple) - 1 else 1,
                    normalization=normalization,
                ),
                nonlinearity(),
            )
            for i, (in_channels, out_channels) in enumerate(zip(
                in_channels_tuple,
                channels_tuple,
                strict=True
            ))
        )
        self.out_conv = conv2d_by_1st_dim(
            in_channels=channels_tuple[-1],
            out_channels=1,
            kernel_size=3,
            stride=1,
            normalization=normalization,
        )

    def forward(
        self,
        input: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        feature_map = []

        batch_size, channels, t = input.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = F.pad(input, (0, n_pad), "reflect")
            t = t + n_pad
        else:
            x = input

        x = x.view(batch_size, channels, t // self.period, self.period)

        for block in self.convs:
            x = block(x)
            feature_map.append(x)

        x = self.out_conv(x)
        feature_map.append(x)
        x = torch.flatten(x, 1, -1)

        return x, feature_map



class MultiPeriodDiscriminator(torch.nn.Module):
    def __init__(
        self,
        kernel_size: int,
        stride: int,
        channels_tuple: tuple[int, ...],
        periods_tuple: tuple[int, ...],
        nonlinearity: ModuleFactory,
    ):
        super(MultiPeriodDiscriminator, self).__init__()
        self.discriminators = nn.ModuleList([
            PeriodDiscriminator(
                period=period,
                kernel_size=kernel_size,
                stride=stride,
                nonlinearity=nonlinearity,
                channels_tuple=channels_tuple,
                use_spectral_norm=False,
            )
            for period in periods_tuple
        ])

    def forward(
        self,
        input: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        outputs = []
        feature_maps = []

        for discriminator in self.discriminators:
            output, feature_map = discriminator(input)
            outputs.append(output)
            feature_maps.append(feature_map)

        return outputs, feature_maps
