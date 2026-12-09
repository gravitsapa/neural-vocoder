import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureLoss(nn.Module):
    def forward(
        self,
        feature_maps_real: list[list[torch.Tensor]],
        feature_maps_gen: list[list[torch.Tensor]],
    ) -> torch.Tensor:
        loss = feature_maps_real[0][0].new_zeros(())

        for feature_map_real, feature_map_gen in zip(
            feature_maps_real,
            feature_maps_gen,
            strict=True,
        ):
            for features_real, features_gen in zip(
                feature_map_real,
                feature_map_gen,
                strict=True,
            ):
                loss += torch.mean(torch.abs(features_real - features_gen))

        return loss
