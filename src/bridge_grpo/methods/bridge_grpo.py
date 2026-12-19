"""Bridge-GRPO: group-relative policy gradient for the residual controller (preprint 3.2).

For G rollouts from one start x0:

    F_n^(g)   = R(X_N^(g)) - beta * sum_{k >= n} l_k^old,(g)          regularised return-to-go
    A_n^(g)   = F_n^(g) - mean_{j != g} F_n^(j)                        leave-one-out baseline
    rho_n^(g) = exp(l_n^theta,(g) - l_n^old,(g))
    loss      = -E[min(rho_n A_n, clip(rho_n, 1 - eps, 1 + eps) A_n)]

The KL term is already inside F, so no penalty is added to the loss; the advantage is not
divided by the group standard deviation (``configs/method/bridge_grpo.yaml`` selects the
variants). Advantages are computed once per batch and fixed during the
``updates_per_batch`` optimisation steps.

    advantage       loo | group_mean | std_normalized
    state_baseline  none | v_star      V*(x, t) = beta log h(x, t), experiment 07

The method sees only rewards and log-ratios, so it works for a state of any shape. Rollouts
of one start are stored next to each other: trajectory ``g`` of start ``i`` is ``i * G + g``.
"""

from __future__ import annotations

import torch

from bridge_grpo.methods.base import Method


class BridgeGRPO(Method):
    def __init__(self, config: dict, beta: float) -> None:
        super().__init__(config, beta)
        if config["state_baseline"] != "none":
            raise NotImplementedError("state_baseline: only 'none' is implemented")

    def advantages(self, reward: torch.Tensor, log_ratio: torch.Tensor, group_size: int) -> torch.Tensor:
        """Advantages (N, B) from terminal rewards (B,) and old log-ratios (N, B)."""
        cost_to_go = log_ratio.flip(0).cumsum(0).flip(0)
        returns = (reward[None] - self.beta * cost_to_go).reshape(len(log_ratio), -1, group_size)
        centered = returns - returns.mean(2, keepdim=True)
        kind = self.config["advantage"]
        if kind == "loo":
            centered = centered * group_size / (group_size - 1)
        elif kind == "std_normalized":
            centered = centered / (returns.std(2, keepdim=True) + 1e-8)
        elif kind != "group_mean":
            raise ValueError(f"unknown advantage '{kind}'")
        return centered.reshape_as(log_ratio)

    def loss(self, batch) -> torch.Tensor:
        """Clipped surrogate; ``batch`` is (new log-ratio, old log-ratio, advantage)."""
        new, old, advantage = batch
        rho, clip = (new - old).exp(), self.config["ppo_clip"]
        return -torch.minimum(rho * advantage, rho.clamp(1 - clip, 1 + clip) * advantage).mean()
