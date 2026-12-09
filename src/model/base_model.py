from abc import ABC, abstractmethod

import torch
import torch.nn as nn
from torch.optim.optimizer import ParamsT

class BaseModel(nn.Module, ABC):
    @abstractmethod
    def generate(self, audio_spectrogram: torch.Tensor, **batch) -> dict:
        pass

    @abstractmethod
    def discriminate(
        self, 
        audio: torch.Tensor, 
        audio_generated: torch.Tensor,
        **batch,
    ) -> dict:
        pass

    @abstractmethod
    def get_parameters(
        self,
        part: str
    ) -> ParamsT:
        pass
