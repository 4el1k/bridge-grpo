"""Terminal rewards R(x) (preprint 5.2) and the smooth surrogate of section 9, action 4.

    SmoothTilt        R(x) = log p_tilt(x) / p_1(x), target weights (0, 0.2, 0.2, 0.6)
                      in the order lower-left, upper-left, lower-right, upper-right
    StepQuadrant      R(x) = 1{x2 > 0} - 1{x1 < 0}; the gradient is zero almost everywhere
    SigmoidSurrogate  R_k(x) = sigmoid(k x2) - sigmoid(-k x1), training only: every method
                      is evaluated on StepQuadrant

A reward exposes ``value(x) -> (n,)`` and, when differentiable, ``gradient(x) -> (n, 2)``.
The KL weight beta is not part of a reward: it is set per run in the experiment matrix.

Port from: notebooks/Bridge_GRPO_AM_comparison.ipynb.
"""

from __future__ import annotations

SOURCE = "notebooks/Bridge_GRPO_AM_comparison.ipynb"


class Reward:
    differentiable: bool = False

    def __init__(self, config: dict) -> None:
        self.config = config

    def value(self, x):  # pragma: no cover - stub
        raise NotImplementedError(f"port from {SOURCE}")


class SmoothTilt(Reward):
    differentiable = True


class StepQuadrant(Reward):
    differentiable = False


class SigmoidSurrogate(Reward):
    differentiable = True
