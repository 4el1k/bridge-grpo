"""Adjoint Matching baseline with the discrete lean adjoint (preprint 3.3).

    g_N = beta^-1 grad R(X_N),      g_n = g_{n+1} + dt * D_x b(x_n, t_n)^T g_{n+1}
    L_AM = E || u_theta(x_n, t_n) - g_{n+1} ||^2

The controller is regressed onto the labels g_{n+1} with the sign convention of the original
AM notebook; trajectories and labels are fixed during the update. On the step reward the
terminal gradient is zero almost everywhere, so AM from zero initialisation gets no signal
and is not run there; with a sigmoid surrogate it is experiment 06.

Port from: notebooks/TSBM_2D_AM_baseline.ipynb.
"""

from __future__ import annotations

from bridge_grpo.methods.base import Method

SOURCE = "notebooks/TSBM_2D_AM_baseline.ipynb"


class AdjointMatching(Method):
    def loss(self, batch):  # pragma: no cover - stub
        raise NotImplementedError(f"port from {SOURCE}")
