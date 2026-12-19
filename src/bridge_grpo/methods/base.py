"""Common interface of the estimators.

A method turns a batch of on-policy rollouts into a loss on the controller parameters.
``trained`` is False for reference policies such as Doob Euler: they fix u and are only
evaluated, so the trainer skips the optimisation loop for them.
"""

from __future__ import annotations


class Method:
    trained: bool = True

    def __init__(self, config: dict, beta: float) -> None:
        self.config = config
        self.beta = beta

    def loss(self, batch):  # pragma: no cover - interface
        raise NotImplementedError
