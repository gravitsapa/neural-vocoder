import torch
import torch.nn as nn


class DiscriminatorLossPart(nn.Module):
    def forward(
        self,
        disc_real_outputs: list[torch.Tensor],
        disc_gen_outputs: list[torch.Tensor],
    ) -> torch.Tensor:
        loss = disc_real_outputs[0].new_zeros(())
        for real_output, gen_output in zip(
            disc_real_outputs,
            disc_gen_outputs,
            strict=True,
        ):
            real_loss = torch.mean((1 - real_output) ** 2)
            gen_loss = torch.mean(gen_output**2)
            loss += real_loss + gen_loss

        return loss


class DiscriminatorLoss(nn.Module):
    def __init__(self):
        super().__init__()

        self.period_loss_fn = DiscriminatorLossPart()
        self.scale_loss_fn = DiscriminatorLossPart()

    def forward(
        self,
        period_disc_real_outputs: list[torch.Tensor],
        period_disc_gen_outputs: list[torch.Tensor],
        scale_disc_real_outputs: list[torch.Tensor],
        scale_disc_gen_outputs: list[torch.Tensor],
        **batch,
    ) -> dict:
        period_loss = self.period_loss_fn(period_disc_real_outputs, period_disc_gen_outputs)
        scale_loss = self.scale_loss_fn(scale_disc_real_outputs, scale_disc_gen_outputs)

        return {
            "discriminator_period_loss": period_loss,
            "discriminator_scale_loss": scale_loss,
            "discriminator_loss": period_loss + scale_loss,
        }
