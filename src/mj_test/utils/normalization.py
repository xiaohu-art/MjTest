# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2020 Preferred Networks, Inc.


from __future__ import annotations

import torch
from tensordict import TensorDict
from torch import nn
from torch.nn.modules.lazy import LazyModuleMixin
from torch.nn.parameter import UninitializedBuffer


class EmpiricalNormalization(LazyModuleMixin, nn.Module):
    """Normalize mean and variance of values based on empirical values.
    """

    def __init__(self, eps: float = 1e-2, until: int | None = None) -> None:
        """Initialize EmpiricalNormalization module.
        
        Args:
            eps: Small value for stability.
            until: If this arg is specified, the module learns input values until the sum of batch sizes exceeds it.
        """
        super().__init__()
        self.eps = eps
        self.until = until
        self.register_buffer("_mean", UninitializedBuffer())
        self.register_buffer("_var", UninitializedBuffer())
        self.register_buffer("_std", UninitializedBuffer())
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))

    def initialize_parameters(self, x: torch.Tensor | TensorDict) -> None:  # type: ignore[override]
        """Creates the statistics, (1, D), from the first input's width."""
        if isinstance(x, TensorDict):
            x = x["normalized"]
        shape = (1, x.shape[-1])
        with torch.no_grad():
            for buffer, value in (
                (self._mean, 0.0),
                (self._var, 1.0),
                (self._std, 1.0),
            ):
                buffer.materialize(shape)
                buffer.fill_(value)

    @property
    def mean(self) -> torch.Tensor:
        """Return the current running mean."""
        return self._mean.squeeze(0).clone()  # type: ignore

    @property
    def std(self) -> torch.Tensor:
        """Return the current running standard deviation."""
        return self._std.squeeze(0).clone()  # type: ignore

    def forward(self, x: torch.Tensor | TensorDict) -> torch.Tensor:
        """Normalize mean and variance of values based on empirical values."""
        if isinstance(x, TensorDict):
            return torch.cat([self._normalize(x["normalized"]), x["raw"]], dim=-1)
        return self._normalize(x)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._mean) / (self._std + self.eps)  # type: ignore

    @torch.jit.unused
    def update(self, x: torch.Tensor | TensorDict) -> None:
        """Learn input values (..., D) without computing the output values of them."""
        if not self.training:
            return
        if self.until is not None and self.count >= self.until:
            return
        if isinstance(x, TensorDict):
            x = x["normalized"]
        x = x.reshape(-1, x.shape[-1])

        count_x = torch.full_like(self.count, x.shape[0])  # type: ignore
        var_x = torch.var(x, dim=0, unbiased=False, keepdim=True)
        mean_x = torch.mean(x, dim=0, keepdim=True)

        if torch.distributed.is_initialized():
            # Compute the global mean first, then combine the local variances around that mean
            local_mean_x = mean_x
            torch.distributed.all_reduce(count_x)
            mean_sum_x = mean_x * x.shape[0]
            torch.distributed.all_reduce(mean_sum_x)
            mean_x = mean_sum_x / count_x
            var_sum_x = x.shape[0] * (var_x + (local_mean_x - mean_x).square())
            torch.distributed.all_reduce(var_sum_x)
            var_x = var_sum_x / count_x

        self.count += count_x
        rate = count_x / self.count
        delta_mean = mean_x - self._mean
        self._mean += rate * delta_mean
        self._var += rate * (var_x - self._var + delta_mean * (mean_x - self._mean))
        self._std.copy_(torch.sqrt(self._var))  # type: ignore

    @torch.jit.unused
    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        """De-normalize values based on empirical values."""
        return y * (self._std + self.eps) + self._mean  # type: ignore
