"""Bridge-GRPO: group-relative policy gradient for the residual controller (preprint 3.2).

For G rollouts from one start x0:

    F_n^(g)   = R(X_N^(g)) - beta * sum_{k >= n} l_k^old,(g)          regularised return-to-go
    A_n^(g)   = F_n^(g) - mean_{j != g} F_n^(j)                        leave-one-out baseline
    rho_n^(g) = exp(l_n^theta,(g) - l_n^old,(g))
    loss      = -E[min(rho_n A_n, clip(rho_n, 1 - eps, 1 + eps) A_n]

The KL term is already inside F, so no penalty is added to the loss; the advantage is not
divided by the group standard deviation (``configs/method/bridge_grpo.yaml`` selects the
variants). Advantages are computed once per batch and fixed during the
``updates_per_batch`` optimisation steps.

    advantage       loo | group_mean | std_normalized
    state_baseline  none | v_star      V*(x, t) = beta log h(x, t), experiment 07

Port from: notebooks/Bridge_GRPO_AM_comparison.ipynb.
"""

from __future__ import annotations

from bridge_grpo.methods.base import Method

SOURCE = "notebooks/Bridge_GRPO_AM_comparison.ipynb"


class BridgeGRPO(Method):
    def loss(self, batch):  # pragma: no cover - stub
        raise NotImplementedError(f"port from {SOURCE}")
