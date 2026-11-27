"""Supervised distillation of the teacher's actions into the student."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from omegaconf import DictConfig
from tensordict import TensorDict

from mj_test.policy.student.networks import Student
from mj_test.utils.optim import CapturedUpdate, build_optimizers, optimize_step


def kl_coefficient(cfg: DictConfig, iteration: int) -> float:
    if cfg.cyclical and iteration > cfg.stop:
        period = cfg.stop - cfg.start + 1
        iteration = cfg.start + (iteration - cfg.start) % period
    progress = min(max(iteration - cfg.start, 0) / (cfg.stop - cfg.start), 1.0)
    return cfg.init + progress * (cfg.end - cfg.init)


def masked_mse(
    x: torch.Tensor, target: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    error = (x - target).square().mean(-1)
    return (error * valid).sum() / valid.sum().clamp_min(1.0)


class StudentLearner:

    def __init__(self, student: Student, cfg: DictConfig) -> None:
        self.student = student
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.unit_weight = float(cfg.prior_mean_unit_norm)
        self.temporal_weight = float(cfg.temporal_action)
        self.params = list(student.parameters())
        device = self.params[0].device
        self.optimizers = build_optimizers([student], cfg.lr, device=device)
        self.kl_coeff = torch.zeros((), device=device)  # Read by the captured graph.
        self._step = CapturedUpdate(self._update_batch)

    def update(
        self, batches: Iterable[TensorDict], kl_coeff: float
    ) -> dict[str, torch.Tensor]:
        self.kl_coeff.fill_(kl_coeff)
        logs: dict[str, list[torch.Tensor]] = {}
        for batch in batches:
            for name, value in self._step(batch).items():
                logs.setdefault(name, []).append(value)
        return {f"Distill/{name}": torch.stack(v).mean() for name, v in logs.items()}

    def _update_batch(self, batch: TensorDict) -> dict[str, torch.Tensor]:
        out = self.student.distill(batch)
        teacher = batch["teacher_action"]
        bc = (out["privileged_action"] - teacher).square().mean()
        p_logvar, q_logvar = out["prior_logvar"], out["posterior_logvar"]
        kl = 0.5 * (
            p_logvar
            - q_logvar
            + torch.exp(q_logvar - p_logvar)
            # posterior_mu is the posterior mean minus the prior mean.
            + out["posterior_mu"].square() * torch.exp(-p_logvar)
            - 1.0
        )
        kl = kl.sum(-1).mean()
        unit = (out["prior_mu"].norm(dim=-1) - 1.0).square().mean()
        temporal = masked_mse(
            out["privileged_action"], batch["prev_action"], batch["prev_valid"].float()
        )
        loss = (
            bc
            + self.kl_coeff * kl
            + self.unit_weight * unit
            + self.temporal_weight * temporal
        )
        grad_norm = optimize_step(
            self.optimizers, loss, self.params, self.max_grad_norm
        )
        return {
            "bc": bc.detach(),
            "kl": kl.detach(),
            "kl_coeff": self.kl_coeff.clone(),
            "prior_mu_norm": out["prior_mu"].norm(dim=-1).mean().detach(),
            "temporal_action": temporal.detach(),
            "grad_norm": grad_norm,
        }
