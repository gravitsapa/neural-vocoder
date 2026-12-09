import torch
import torch.nn as nn

from src.model.common import ModuleFactory
from src.model.hifi_gan.conv import WeightInitializer, inner_conv1d_same_padding


class ResCell(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        nonlinearity: ModuleFactory,
        init_weight: WeightInitializer | None = None,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nonlinearity(),
            inner_conv1d_same_padding(
                channels, kernel_size, dilation, normalization="weight_norm",
                init_weight=init_weight,
            ),
            nonlinearity(),
            inner_conv1d_same_padding(
                channels, kernel_size, 1, normalization="weight_norm",
                init_weight=init_weight,
            ),
        )

    def forward(
        self,
        input: torch.Tensor,
    ) -> torch.Tensor:
        return input + self.net(input)
        


class ResBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilations: tuple[int, ...],
        nonlinearity: ModuleFactory,
        init_weight: WeightInitializer | None = None,
    ):
        super().__init__()

        self.net = nn.Sequential(*[
            ResCell(channels, kernel_size, dilation, nonlinearity, init_weight)
            for dilation in dilations
        ])

    def forward(
        self,
        input: torch.Tensor,
    ) -> torch.Tensor:
        return self.net(input)
