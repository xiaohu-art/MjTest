"""Conditional-VAE student distilled from the tracking teacher."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch import nn

from mj_test.utils.mlp import build_mlp
from mj_test.utils.normalization import EmpiricalNormalization


def sphere_sample(
    mean: torch.Tensor, logvar: torch.Tensor, noise: torch.Tensor
) -> torch.Tensor:
    return F.normalize(mean + torch.exp(0.5 * logvar) * noise, dim=-1)


class Student(nn.Module):

    def __init__(
        self,
        action_dim: int,
        latent_dim: int,
        condition_dim: int,
        head_dims: tuple[int, ...],
        prior_dims: tuple[int, ...],
        posterior_dims: tuple[int, ...],
        decoder_dims: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.proprio_normalizer = EmpiricalNormalization()
        self.goal_normalizer = EmpiricalNormalization()
        self.masked_goal_normalizer = EmpiricalNormalization()
        
        self.posterior_net = build_mlp(posterior_dims, 2 * latent_dim)
        self.prior_net = nn.Sequential(
            build_mlp(prior_dims[:-1], prior_dims[-1]),
            nn.LayerNorm(prior_dims[-1]),
            nn.GELU(),
        )
        
        self.condition_head = build_mlp(head_dims, condition_dim)
        self.mu_head = build_mlp(head_dims, latent_dim)
        self.logvar_head = build_mlp(head_dims, latent_dim)
        self.fusion = build_mlp(head_dims, condition_dim)  # [d, latent] -> h.
        self.decoder = build_mlp(decoder_dims, action_dim)

    def forward(self, obs: TensorDict) -> torch.Tensor:
        proprio = self.proprio_normalizer(obs["proprio"])
        condition, mu, logvar = self.prior_forward(proprio, obs)
        latent = sphere_sample(mu, logvar, obs["latent_noise"])
        return self.decode(condition, latent, proprio)

    def distill(self, obs: TensorDict) -> TensorDict:
        """Runs the prior and the posterior; both decode with the prior's d."""
        proprio = self.proprio_normalizer(obs["proprio"])
        noise = obs["latent_noise"]
        condition, prior_mu, prior_logvar = self.prior_forward(proprio, obs)
        posterior_mu, posterior_logvar = self.posterior_forward(obs)
        posterior = sphere_sample(prior_mu + posterior_mu, posterior_logvar, noise)
        privileged_action = self.decode(condition, posterior, proprio)
        return TensorDict(
            {
                "privileged_action": privileged_action,
                "prior_mu": prior_mu,
                "prior_logvar": prior_logvar,
                "posterior_mu": posterior_mu,
                "posterior_logvar": posterior_logvar,
            },
            batch_size=privileged_action.shape[:1],
        )

    def update_normalization(self, obs: TensorDict) -> None:
        """Updates the input normalizers with real observations."""
        normalizers = (
            self.proprio_normalizer,
            self.goal_normalizer,
            self.masked_goal_normalizer,
        )
        groups = ("proprio", "goal", "masked_goal")
        for normalizer, group in zip(normalizers, groups, strict=True):
            normalizer.train()
            normalizer.update(obs[group])
            normalizer.eval()

    def prior_forward(
        self, proprio: torch.Tensor, obs: TensorDict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns the prior's condition d (B, C), mean and log variance (B, Z)."""
        x = torch.cat(
            [
                proprio,
                self.proprio_normalizer(obs["proprio_history"]).flatten(1),
                self.masked_goal_normalizer(obs["masked_goal"]),
            ],
            dim=-1,
        )
        features = self.prior_net(x)
        return (
            self.condition_head(features),
            self.mu_head(features),
            self.logvar_head(features),
        )

    def posterior_forward(self, obs: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        return self.posterior_net(self.goal_normalizer(obs["goal"])).chunk(2, dim=-1)

    def decode(
        self, condition: torch.Tensor, latent: torch.Tensor, proprio: torch.Tensor
    ) -> torch.Tensor:
        fused = self.fusion(torch.cat([condition, latent], dim=-1))
        return self.decoder(torch.cat([fused, proprio], dim=-1))
