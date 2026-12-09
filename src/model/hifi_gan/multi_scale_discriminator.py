import torch
import torch.nn as nn

from src.model.common import ModuleFactory
from src.model.hifi_gan.conv import conv1d_same_padding


class ScaleDiscriminator(nn.Module):
    def __init__(
        self,
        nonlinearity: ModuleFactory,
        use_spectral_norm: bool,
        channels_tuple: tuple[int, ...],
        kernel_sizes: tuple[int, ...],
        strides: tuple[int, ...],
        groups_tuple: tuple[int, ...],
    ):
        super().__init__()

        normalization = "spectral_norm" if use_spectral_norm else "weight_norm"

        in_channels_tuple = (1,) + channels_tuple[:-1]
        self.convs = nn.ModuleList(
            nn.Sequential(
                conv1d_same_padding(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    normalization=normalization,
                    stride=stride,
                    groups=groups,
                ),
                nonlinearity(),
            )
            for in_channels, out_channels, kernel_size, stride, groups in zip(
                in_channels_tuple,
                channels_tuple,
                kernel_sizes,
                strides,
                groups_tuple,
                strict=True,
            )
        )
        self.out_conv = conv1d_same_padding(
            in_channels=channels_tuple[-1],
            out_channels=1,
            kernel_size=3,
            normalization=normalization,
        )

    def forward(
        self,
        input: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        feature_map = []
        x = input
        for block in self.convs:
            x = block(x)
            feature_map.append(x)

        x = self.out_conv(x)
        feature_map.append(x)
        x = torch.flatten(x, 1, -1)

        return x, feature_map


class MultiScaleDiscriminator(nn.Module):
    def __init__(
        self,
        nonlinearity: ModuleFactory,
        channels_tuple: tuple[int, ...],
        kernel_sizes: tuple[int, ...],
        strides: tuple[int, ...],
        groups_tuple: tuple[int, ...],
    ):
        super().__init__()

        self.discriminators = nn.ModuleList(
            ScaleDiscriminator(
                nonlinearity=nonlinearity,
                use_spectral_norm=use_spectral_norm,
                channels_tuple=channels_tuple,
                kernel_sizes=kernel_sizes,
                strides=strides,
                groups_tuple=groups_tuple,
            )
            for use_spectral_norm in (True, False, False)
        )
        self.meanpools = nn.ModuleList(
            nn.AvgPool1d(kernel_size=4, stride=2, padding=2)
            for _ in range(len(self.discriminators) - 1)
        )

    def forward(
        self,
        input: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        outputs = []
        feature_maps = []
        x = input
        for i, discriminator in enumerate(self.discriminators):
            if i > 0:
                x = self.meanpools[i - 1](x)
            output, feature_map = discriminator(x)
            outputs.append(output)
            feature_maps.append(feature_map)

        return outputs, feature_maps
