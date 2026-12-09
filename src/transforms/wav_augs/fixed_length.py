import random

import torch
import torch.nn.functional as F
from torch import nn


class FixedLength(nn.Module):
    def __init__(self, length: int):
        super().__init__()
        if length <= 0:
            raise ValueError("length must be positive")
        self.length = length

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        num_samples = waveform.shape[-1]
        if num_samples > self.length:
            start = random.randint(0, num_samples - self.length)
            return waveform[..., start : start + self.length]
        if num_samples < self.length:
            return F.pad(waveform, (0, self.length - num_samples))
        return waveform
