"""Conditional SNIS reference for q*(. | x0) and J* (preprint 5.4).

For each of 128 common starts x0, 128 rollouts of the base bridge are weighted by
w_i ∝ exp(R(Y_i) / beta) (self-normalised inside the group). The result feeds TV_quad and
the estimate of J*. It is a finite-sample reference: its error enters every comparison
with the "optimal" conditional distribution.

    conditional_snis(reward, beta, x0, n_rollouts) -> dict with weights, mean_R, ess

Port from: notebooks/Bridge_GRPO_AM_comparison.ipynb.
"""

from __future__ import annotations

SOURCE = "notebooks/Bridge_GRPO_AM_comparison.ipynb"


def conditional_snis(reward, beta: float, x0, n_rollouts: int) -> dict:  # pragma: no cover - stub
    raise NotImplementedError(f"port from {SOURCE}")
