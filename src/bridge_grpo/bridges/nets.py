"""Networks of section 5 of the preprint.

    DriftMLP     base drift b_psi(x, t):    MLP 3 -> 128 -> 128 -> 2, SiLU
    Controller   residual control u_theta:  MLP 3 -> 64 -> 64 -> 2, SiLU, zero output layer

The input is the 2-D state concatenated with a time feature (3 inputs). The controller
starts at u = 0, so the controlled bridge equals the base bridge before training.

Port from: notebooks/TSBM_2D_AM_baseline.ipynb (architecture and time preconditioning).
"""

from __future__ import annotations

BASE_SOURCE = "notebooks/TSBM_2D_AM_baseline.ipynb"


class DriftMLP:
    """Base drift; ``x`` is (n, 2), ``t`` is (n,), the output is (n, 2)."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def __call__(self, x, t):  # pragma: no cover - stub
        raise NotImplementedError(f"port from {BASE_SOURCE}")


class Controller(DriftMLP):
    """Residual controller u_theta with a zero-initialised output layer."""
