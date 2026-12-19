"""Binary ink reward of the image pilot."""

from __future__ import annotations


def mean_ink(x):
    """Mean brightness of every image, pixels rescaled from [-1, 1] to [0, 1]."""
    return ((x.clamp(-1, 1) + 1) / 2).mean((-3, -2, -1))


class InkThreshold:
    differentiable = False

    def __init__(self, config: dict) -> None:
        self.threshold = float(config["threshold"])

    def value(self, x):
        return (mean_ink(x) > self.threshold).float()
