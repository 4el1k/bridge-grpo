"""Pretraining of the base bridge by DSBM: alternating forward/backward drift matching.

The pretrained notebook alternates the training of the forward and the backward drift and
saves the forward drift, the mixture parameters and the number of Euler steps in ``base.pt``
(preprint 5.1). Pretraining and fine-tuning are separate: fine-tuning only reads the checkpoint.

    pretrain(config) -> state dict      train the bridge described by a bridge config
    load(config) -> (DriftMLP, meta)    read the frozen forward drift and its metadata

Port from: notebooks/TSBM_2D_AM_baseline.ipynb.
To record before publication: sha256 of ``base.pt`` and its pretraining mode (pilot / full).
"""

from __future__ import annotations

BASE_SOURCE = "notebooks/TSBM_2D_AM_baseline.ipynb"


def pretrain(config: dict) -> dict:  # pragma: no cover - stub
    raise NotImplementedError(f"port from {BASE_SOURCE}")


def load(config: dict) -> tuple:  # pragma: no cover - stub
    raise NotImplementedError(f"port from {BASE_SOURCE}")
