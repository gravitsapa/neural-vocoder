import torch
import torch.nn as nn

from src.loss.mel_spec_loss import L1MelSpecLoss
from src.loss.feature_loss import FeatureLoss
from src.loss.gen_prediction_loss import GenPredictionLoss


class GeneratorLoss(nn.Module):
    def __init__(
        self,
        loss_mel_spec_lambda: float,
        feature_loss_lambda: float,
        generator_loss_lambda: float,
    ):
        super().__init__()

        self.loss_mel_spec_lambda = loss_mel_spec_lambda
        self.feature_loss_lambda = feature_loss_lambda
        self.generator_loss_lambda = generator_loss_lambda

        self.mel_spec_loss_fn = L1MelSpecLoss()
        self.period_feature_loss_fn = FeatureLoss()
        self.scale_feature_loss_fn = FeatureLoss()
        self.period_generator_loss_fn = GenPredictionLoss()
        self.scale_generator_loss_fn = GenPredictionLoss()

    def forward(
        self,
        audio_spectrogram: torch.Tensor,
        audio_generated_spectrogram: torch.Tensor,
        period_feature_maps_real: list[list[torch.Tensor]],
        period_feature_maps_gen: list[list[torch.Tensor]],
        scale_feature_maps_real: list[list[torch.Tensor]],
        scale_feature_maps_gen: list[list[torch.Tensor]],
        period_disc_gen_outputs: list[torch.Tensor],
        scale_disc_gen_outputs: list[torch.Tensor],
        **batch,
    ) -> dict:
        output = {
            "mel_spec_loss": self.mel_spec_loss_fn(audio_spectrogram, audio_generated_spectrogram),
            "period_feature_loss": self.period_feature_loss_fn(period_feature_maps_real, period_feature_maps_gen),
            "scale_feature_loss": self.scale_feature_loss_fn(scale_feature_maps_real, scale_feature_maps_gen),
            "period_gen_prediction_loss": self.period_generator_loss_fn(period_disc_gen_outputs),
            "scale_gen_prediction_loss": self.scale_generator_loss_fn(scale_disc_gen_outputs),
        }
        output["generator_loss"] = (
            self.loss_mel_spec_lambda * output["mel_spec_loss"] + 
            self.feature_loss_lambda * (output["period_feature_loss"] + output["scale_feature_loss"]) + 
            self.generator_loss_lambda * (output["period_gen_prediction_loss"] + output["scale_gen_prediction_loss"])
        )

        return output
