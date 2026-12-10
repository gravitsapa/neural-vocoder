import torch.nn as nn
import torch

from transformers import FastSpeech2ConformerModel, FastSpeech2ConformerTokenizer

from src.model.base_acoustic_model import BaseAcousticModel

class FastSpeech2Conformer(BaseAcousticModel):
    def __init__(
        self,
        device_map: str="auto",
        model_name: str="espnet/fastspeech2_conformer"
    ):
        super().__init__()

        self.tokenizer = FastSpeech2ConformerTokenizer.from_pretrained(
            model_name
        )

        self.model = FastSpeech2ConformerModel.from_pretrained(
            model_name,
            device_map=device_map,
        )

    def forward(
        self,
        text: list[str],
        **batch,
    ) -> dict:
        inputs = self.tokenizer(
            text, 
            return_tensors="pt",
            padding=True
        ).to(self.model.device)

        output_dict = self.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            return_dict=True
        )
        mel_lengths = output_dict["duration_outputs"].masked_fill(
            ~inputs["attention_mask"].bool(), 0
        ).sum(dim=-1)
        spectrogram = output_dict["spectrogram"].transpose(1, 2)
        return {
            "synth_audio_spectrogram": spectrogram,
            "synth_audio_spectrogram_length": mel_lengths, 
        }
