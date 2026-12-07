"""Policies for comparing which portfolio observations the actor uses."""

import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.sac.policies import Actor, SACPolicy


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


class FractionOnlySACPolicy(SACPolicy):
    """Keep remaining time available only to the SAC critics."""

    def make_actor(self, features_extractor: BaseFeaturesExtractor | None = None) -> Actor:
        """Mask remaining time before computing both action distribution parameters."""
        actor = super().make_actor(features_extractor)
        actor.latent_pi = torch.nn.Sequential(_HideRemainingTime(), actor.latent_pi)
        return actor
