from functools import partial

import torch
import torch.nn as nn

from src.model.hifi_gan.res_block import ResBlock
from src.model.hifi_gan.conv import WeightInitializer, conv1d_same_padding
from src.model.hifi_gan.upsample import upsample
from src.model.common import ModuleFactory


class ResBlocksSum(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_sizes: tuple[int, ...],
        dilations_tuple: tuple[tuple[int, ...], ...],
        nonlinearity: ModuleFactory,
        init_weight: WeightInitializer | None = None,
    ):
        super().__init__()

        self.res_blocks = nn.ModuleList([
            ResBlock(
                channels,
                kernel_size,
                dilations,
                nonlinearity,
                init_weight,
            )
            for kernel_size, dilations in zip(
                kernel_sizes,
                dilations_tuple,
                strict=True,
            )
        ])

    def forward(
        self,
        input: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.zeros_like(input)
        for res_block in self.res_blocks:
            x += res_block(input)
        x /= len(self.res_blocks)

        return x

class UpsampleBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        upsample_kernel_size: int,
        upsample_rate: int,
        resblock_kernel_sizes: tuple[int, ...],
        resblock_dilations_tuple: tuple[tuple[int, ...], ...],
        nonlinearity: ModuleFactory,
        init_weight: WeightInitializer | None = None,
    ):
        super().__init__()

        self.net = nn.Sequential(*[
            nonlinearity(),
            upsample(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=upsample_kernel_size,
                upsample_rate=upsample_rate,
                normalization="weight_norm",
                init_weight=init_weight,
            ),
            ResBlocksSum(
                channels=out_channels,
                kernel_sizes=resblock_kernel_sizes,
                dilations_tuple=resblock_dilations_tuple,
                nonlinearity=nonlinearity,
                init_weight=init_weight,
            )
        ])

    def forward(
        self,
        input: torch.Tensor,
    ) -> torch.Tensor:
        return self.net(input)


class Generator(nn.Module):
    def __init__(
        self,
        in_channels: int,
        initial_channels: int,
        upsample_kernel_sizes: tuple[int, ...],
        upsample_rates: tuple[int, ...],
        resblock_kernel_sizes: tuple[int, ...],
        resblock_dilations_tuple: tuple[tuple[int, ...], ...],
        nonlinearity: ModuleFactory,
        out_channels: int=1,
    ):
        super().__init__()

        init_weight = partial(nn.init.normal_, mean=0.0, std=0.01)
        self.in_conv = conv1d_same_padding(
            in_channels=in_channels,
            out_channels=initial_channels,
            kernel_size=7,
            normalization="weight_norm",
        )

        self.net = nn.Sequential(*[
            UpsampleBlock(
                in_channels=initial_channels // 2**i,
                out_channels=initial_channels // 2**(i + 1),
                upsample_kernel_size=upsample_kernel_size,
                upsample_rate=upsample_rate,
                resblock_kernel_sizes=resblock_kernel_sizes,
                resblock_dilations_tuple=resblock_dilations_tuple,
                nonlinearity=nonlinearity,
                init_weight=init_weight,
            )
            for i, (upsample_kernel_size, upsample_rate) in enumerate(zip(
                upsample_kernel_sizes,
                upsample_rates,
                strict=True,
            ))
        ])

        self.head = nn.Sequential(
            nonlinearity(),
            conv1d_same_padding(
                in_channels=initial_channels // 2**len(self.net),
                out_channels=out_channels,
                kernel_size=7,
                normalization="weight_norm",
                init_weight=init_weight,
            ),
            nn.Tanh(),
        )

    def forward(
        self,
        input: torch.Tensor,
    ) -> torch.Tensor:
        x = input
        x = self.in_conv(x)
        x = self.net(x)
        x = self.head(x)
        return x
