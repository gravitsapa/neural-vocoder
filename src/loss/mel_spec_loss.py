import torch
import torch.nn as nn
import torch.nn.functional as F


class L1MelSpecLoss(nn.Module):
    def forward(
        self,
        real_mel: torch.Tensor,
        gen_mel: torch.Tensor,
    ) -> torch.Tensor:
        return F.l1_loss(real_mel, gen_mel)
