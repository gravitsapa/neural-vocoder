import torch
import torch.nn as nn
import torch.nn.functional as F


class GenPredictionLoss(nn.Module):
    def forward(
        self,
        disc_gen_outputs: list[torch.Tensor],
    ) -> torch.Tensor:
        loss = disc_gen_outputs[0].new_zeros(())

        for gen_output in disc_gen_outputs:
            loss += torch.mean((1 - gen_output) ** 2)

        return loss
