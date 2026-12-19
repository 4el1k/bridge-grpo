"""Backward Kolmogorov recursion for h(x, t) = E_P[exp(R(X_1) / beta) | X_t = x] (preprint 4).

    d_t h + b . grad h + 1/2 Laplacian h = 0,    h(x, 1) = exp(R(x) / beta),    u* = grad log h

    ChainTilt   one substep per transition (N = 40): approximates the discrete optimum J_N*.
                The optimal discrete transitions are not Gaussian with a fixed covariance,
                so J_N* is an upper bound for the controller class.
    PDETilt     four substeps per transition (160 steps): approximation of the continuous
                problem; supplies the field grad log h used by Doob Euler.

The tilted terminal marginal is obtained by transporting the initial mass divided by h_0
along the base dynamics and multiplying by h_N; the total mass is checked.

    solve(reward, beta) -> dict with J_star, h, tilted_marginal, mass_error

Port from: notebooks/Bridge_GRPO_Kolmogorov.ipynb.
"""

from __future__ import annotations

SOURCE = "notebooks/Bridge_GRPO_Kolmogorov.ipynb"


class ChainTilt:
    def __init__(self, config: dict) -> None:
        self.config = config

    def solve(self, reward, beta: float) -> dict:  # pragma: no cover - stub
        raise NotImplementedError(f"port from {SOURCE}")


class PDETilt(ChainTilt):
    """Same recursion with four substeps per transition; also returns the field grad log h."""
