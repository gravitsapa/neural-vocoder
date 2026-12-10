import torch
import torch.nn.functional as F

from src.metrics.base_metric import BaseMetric


class MelL1(BaseMetric):
    def __init__(self, name: str = "mel_spec_loss"):
        super().__init__(name=name)

    @torch.no_grad()
    def __call__(
        self,
        audio_reference_spectrogram: torch.Tensor,
        audio_generated_spectrogram: torch.Tensor,
        **batch,
    ) -> dict:
        if audio_reference_spectrogram.shape != audio_generated_spectrogram.shape:
            raise ValueError("Reference and generated mel spectrograms must have the same shape")

        batch_size = audio_reference_spectrogram.shape[0]
        if batch_size == 0:
            return {"numerator": 0.0, "denominator": 0}
        loss = F.l1_loss(audio_reference_spectrogram, audio_generated_spectrogram)
        return {"numerator": loss.item() * batch_size, "denominator": batch_size}

    def avg_type(self) -> str:
        return "mean"

    def inference_only(self) -> bool:
        return True

    def requires_aligned_audio(self) -> bool:
        return True
