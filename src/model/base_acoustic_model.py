from abc import ABC, abstractmethod

import torch.nn as nn
import torch


class BaseAcousticModel(nn.Module, ABC):
    @abstractmethod
    def forward(
        self,
        text: list[str],
        **batch,
    ) -> dict:
        pass
