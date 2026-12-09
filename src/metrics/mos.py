import torch
from torch import nn

from src.metrics.base_metric import BaseMetric


class MOS(BaseMetric):
    def __init__(
        self,
        device: str | torch.device,
        name: str = "utmos22_strong",
    ):
        super().__init__(name=name)
        self._device = torch.device(device)
        predictor: nn.Module = torch.hub.load(
            "tarepan/SpeechMOS:v1.2.0",
            "utmos22_strong",
            trust_repo=True,
        )
        self._predictor = predictor.to(self._device).requires_grad_(False).eval()

    @torch.inference_mode()
    def __call__(
        self,
        *,
        audio_generated: torch.Tensor,
        sample_rate: int,
        audio_generated_length: torch.Tensor,
        **batch,
    ) -> dict:
        if audio_generated.ndim == 3 and audio_generated.shape[1] == 1:
            audio_generated = audio_generated.squeeze(1)
        if audio_generated.ndim != 2:
            raise ValueError("audio_generated must have shape [B, T] or [B, 1, T]")

        batch_size, padded_length = audio_generated.shape

        lengths = audio_generated_length.tolist()

        if len(lengths) != batch_size:
            raise ValueError("Expected one audio length per generated utterance")

        audio_generated = audio_generated.to(device=self._device, dtype=torch.float32)

        with torch.autocast(device_type=self._device.type, enabled=False):
            score_sum = torch.zeros((), device=self._device)
            for waveform, length in zip(audio_generated, lengths, strict=True):
                waveform = waveform[:length].unsqueeze(0)
                score_sum += self._predictor(waveform, sample_rate).sum()
        return {"numerator": score_sum.item(), "denominator": batch_size}

    def avg_type(self) -> str:
        return "mean"

    def inference_only(self) -> bool:
        return True

    def needs_ground_true(self) -> bool:
        return False
