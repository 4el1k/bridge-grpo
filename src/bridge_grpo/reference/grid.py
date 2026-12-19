"""Grid of the numerical reference (preprint 4.1): uniform 200 x 200 on [-6, 6]^2.

One backward semi-Lagrangian step of size delta: Gaussian convolution of the next time
layer with variance delta (kernel truncated at 5 sigma), then bilinear interpolation at
x + delta * b_psi(x, t). Outside the domain the nearest value is used.

    build_grid(config) -> (points, delta_space)
    convolve(layer, variance, truncation_sigmas)
    advect(layer, drift, t, delta)
    gradient_log(layer)        grad log h by finite differences, the field of Doob Euler

Port from: notebooks/Bridge_GRPO_Kolmogorov.ipynb.
"""

from __future__ import annotations

SOURCE = "notebooks/Bridge_GRPO_Kolmogorov.ipynb"


def build_grid(config: dict):  # pragma: no cover - stub
    raise NotImplementedError(f"port from {SOURCE}")


def convolve(layer, variance: float, truncation_sigmas: float = 5.0):  # pragma: no cover - stub
    raise NotImplementedError(f"port from {SOURCE}")


def advect(layer, drift, t: float, delta: float):  # pragma: no cover - stub
    raise NotImplementedError(f"port from {SOURCE}")


def gradient_log(layer):  # pragma: no cover - stub
    raise NotImplementedError(f"port from {SOURCE}")
