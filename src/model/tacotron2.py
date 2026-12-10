import torch
from torch.nn.utils.rnn import pad_sequence

from src.model.base_acoustic_model import BaseAcousticModel


NVIDIA_TORCH_HUB = "NVIDIA/DeepLearningExamples:torchhub"


class NvidiaTacotron2(BaseAcousticModel):
    def __init__(
        self,
        max_decoder_steps: int = 2500,
    ):
        super().__init__()

        self.model = torch.hub.load(
            NVIDIA_TORCH_HUB, "nvidia_tacotron2", model_math="fp32", trust_repo=True
        )
        self.model.decoder.max_decoder_steps = max_decoder_steps
        self.text_utils = torch.hub.load(
            NVIDIA_TORCH_HUB, "nvidia_tts_utils", trust_repo=True
        )

    def forward(self, text: list[str], **batch) -> dict:
        device = next(self.model.parameters()).device
        spectrograms = []
        lengths = []
        for item in text:
            tokens, input_length = self.text_utils.prepare_input_sequence(
                [item], cpu_run=True
            )
            if tokens.numel() == 0:
                raise ValueError(f"Tacotron 2 could not tokenize {item!r}")
            mel, mel_length, _ = self.model.infer(
                tokens.to(device), input_length.to(device)
            )
            length = int(mel_length[0])
            spectrograms.append(mel[0, :, :length].transpose(0, 1))
            lengths.append(mel_length[0])

        padded = pad_sequence(spectrograms, batch_first=True)
        return {
            "synth_audio_spectrogram": padded.transpose(1, 2),
            "synth_audio_spectrogram_length": torch.stack(lengths),
        }
