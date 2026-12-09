import torch
import torch.nn.functional as F
from torch import nn
from torchaudio.transforms import MelSpectrogram


class LogMelSpectrogramFunctor(nn.Module):
    def __init__(
        self,
        sample_rate: int,
        n_fft: int,
        win_length: int,
        hop_length: int,
        n_mels: int,
        f_min: float,
        f_max: float | None,
    ):
        super().__init__()
        if not 0 < hop_length <= n_fft:
            raise ValueError("hop_length must be positive and no greater than n_fft")
        self.padding = (n_fft - hop_length) // 2
        self.transform = MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            power=1.0,
            center=False,
            norm="slaney",
            mel_scale="slaney",
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if self.padding:
            if waveform.ndim == 1:
                waveform = F.pad(
                    waveform.unsqueeze(0), (self.padding, self.padding), mode="reflect"
                ).squeeze(0)
            else:
                waveform = F.pad(waveform, (self.padding, self.padding), mode="reflect")
        return self.transform(waveform).clamp_min(1e-5).log()
