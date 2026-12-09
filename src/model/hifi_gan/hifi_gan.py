from typing import Any
import itertools

import torch
from torch.optim.optimizer import ParamsT

from src.model.base_model import BaseModel
from src.model.common import ModuleFactory
from src.model.hifi_gan.generator import Generator
from src.model.hifi_gan.multi_period_discriminator import MultiPeriodDiscriminator
from src.model.hifi_gan.multi_scale_discriminator import MultiScaleDiscriminator


class HiFiGAN(BaseModel):
    def __init__(
        self,
        *,
        in_channels: int,
        initial_channels: int,
        upsample_kernel_sizes: tuple[int, ...],
        upsample_rates: tuple[int, ...],
        resblock_kernel_sizes: tuple[int, ...],
        resblock_dilations_tuple: tuple[tuple[int, ...], ...],
        mpd_kernel_size: int,
        mpd_stride: int,
        mpd_channels_tuple: tuple[int, ...],
        mpd_periods_tuple: tuple[int, ...],
        msd_channels_tuple: tuple[int, ...],
        msd_kernel_sizes: tuple[int, ...],
        msd_strides: tuple[int, ...],
        msd_groups_tuple: tuple[int, ...],
        nonlinearity: ModuleFactory,
    ):
        super().__init__()

        self.generator = Generator(
            in_channels=in_channels,
            initial_channels=initial_channels,
            upsample_kernel_sizes=upsample_kernel_sizes,
            upsample_rates=upsample_rates,
            resblock_kernel_sizes=resblock_kernel_sizes,
            resblock_dilations_tuple=resblock_dilations_tuple,
            nonlinearity=nonlinearity,
        )
        self.mpd = MultiPeriodDiscriminator(
            kernel_size=mpd_kernel_size,
            stride=mpd_stride,
            channels_tuple=mpd_channels_tuple,
            periods_tuple=mpd_periods_tuple,
            nonlinearity=nonlinearity,
        )
        self.msd = MultiScaleDiscriminator(
            channels_tuple=msd_channels_tuple,
            kernel_sizes=msd_kernel_sizes,
            strides=msd_strides,
            groups_tuple=msd_groups_tuple,
            nonlinearity=nonlinearity,
        )

    def generate(self, audio_spectrogram: torch.Tensor, **batch) -> dict:
        return {"audio_generated": self.generator(audio_spectrogram)}

    def discriminate(
        self,
        audio: torch.Tensor,
        audio_generated: torch.Tensor,
        **batch,
    ) -> dict:
        results = {}
        for name, discriminator in (("period", self.mpd), ("scale", self.msd)):
            real_outputs, real_feature_maps = discriminator(audio)
            generated_outputs, generated_feature_maps = discriminator(audio_generated)
            results.update({
                f"{name}_{key}": val
                for key, val in {
                    "disc_real_outputs": real_outputs,
                    "disc_gen_outputs": generated_outputs,
                    "feature_maps_real": real_feature_maps,
                    "feature_maps_gen": generated_feature_maps,
                }.items()
            })
        return results

    def forward(self, audio_spectrogram: torch.Tensor) -> dict:
        return self.generate(audio_spectrogram)

    def get_parameters(self, part: str) -> ParamsT:
        if part == "generator":
            return self.generator.parameters()
        elif part == "discriminator":
            return itertools.chain(self.mpd.parameters(), self.msd.parameters())
        raise ValueError(f"Unknown part {part}. Cannot get parameters.")
