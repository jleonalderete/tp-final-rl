"""Policies for comparing which portfolio observations the actor uses."""

import torch
from stable_baselines3.common.policies import ActorCriticPolicy


class _HideRemainingTime(torch.nn.Module):
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Keep the risky fraction and zero the remaining-time input."""
        return torch.cat((features[:, :1], torch.zeros_like(features[:, 1:])), dim=1)


class FractionOnlyActorPolicy(ActorCriticPolicy):
    """Use the risky fraction for actions and both portfolio inputs for values."""

    def _build_mlp_extractor(self) -> None:
        super()._build_mlp_extractor()
        # Keep the control's layer shapes and seeded initialization.
        self.mlp_extractor.policy_net = torch.nn.Sequential(
            _HideRemainingTime(), self.mlp_extractor.policy_net
        )
