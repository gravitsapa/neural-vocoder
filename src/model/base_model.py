from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BaseModel(nn.Module, ABC):
    @abstractmethod
    def generate(self, audio_spectrogram: torch.Tensor) -> dict:
        pass

    @abstractmethod
    def discriminate(
        self, 
        audio: torch.Tensor, 
        audio_generated: torch.Tensor
    ) -> dict:
        pass
