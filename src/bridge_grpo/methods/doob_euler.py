"""Doob Euler: rollouts of the base chain with the field u = grad log h of the PDE reference.

Not a trained method: the controller is replaced by grad log h(x, t) from ``PDETilt`` on the
original N steps and evaluated with the same protocol as the trained controllers. It is a
practically achievable reference for the Gaussian policy class, not a proven maximum within
that class (preprint 4.1).

Port from: notebooks/Bridge_GRPO_AM_comparison.ipynb.
"""

from __future__ import annotations

from bridge_grpo.methods.base import Method

SOURCE = "notebooks/Bridge_GRPO_AM_comparison.ipynb"


class DoobEuler(Method):
    trained = False

    def loss(self, batch):  # pragma: no cover - reference policy, nothing to optimise
        raise NotImplementedError(f"port from {SOURCE}")
