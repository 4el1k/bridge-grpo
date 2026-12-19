"""Named configs of the groups ``reward``, ``method`` and ``reference`` -> implementation.

Entries are strings so that ``python -m bridge_grpo plan`` works without torch; the module is
imported only when an implementation is used (:func:`load`). ``status`` is one of

    stub      module skeleton exists, bodies raise NotImplementedError until the
              notebook code is ported (``port_from``)
    planned   config and source (``ref``) exist, no module yet
    implemented  usable

Every config name has an entry and every entry has a config (checked in tests).
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass

from bridge_grpo.config import ConfigError

STATUSES = ("stub", "planned", "implemented")


@dataclass(frozen=True)
class Implementation:
    target: str  # "package.module:attribute"
    status: str
    port_from: str = ""
    ref: str = ""


_NOTEBOOK = "notebooks/Bridge_GRPO_AM_comparison.ipynb"

IMPLEMENTATIONS: dict[str, dict[str, Implementation]] = {
    "reward": {
        "smooth_tilt": Implementation("bridge_grpo.rewards.tilt:SmoothTilt", "stub", _NOTEBOOK, "preprint 5.2"),
        "step_quadrant": Implementation("bridge_grpo.rewards.tilt:StepQuadrant", "stub", _NOTEBOOK, "preprint 5.2"),
        "sigmoid_surrogate": Implementation(
            "bridge_grpo.rewards.tilt:SigmoidSurrogate", "stub", _NOTEBOOK, "preprint 9, action 4"
        ),
        "rare_disk": Implementation(
            "bridge_grpo.rewards.tilt:RareDisk", "planned", ref="Umbrella_RL_2D.md, section 2"
        ),
        "rare_disk_discovery": Implementation(
            "bridge_grpo.rewards.tilt:RareDisk", "planned", ref="Umbrella_RL_2D.md, section 6"
        ),
    },
    "method": {
        "bridge_grpo": Implementation(
            "bridge_grpo.methods.bridge_grpo:BridgeGRPO", "stub", _NOTEBOOK, "preprint 3.2"
        ),
        "adjoint_matching": Implementation(
            "bridge_grpo.methods.adjoint_matching:AdjointMatching",
            "stub",
            "notebooks/TSBM_2D_AM_baseline.ipynb",
            "preprint 3.3",
        ),
        "doob_euler": Implementation(
            "bridge_grpo.methods.doob_euler:DoobEuler", "stub", _NOTEBOOK, "preprint 4.1"
        ),
        "ram": Implementation(
            "bridge_grpo.methods.ram:RAM",
            "planned",
            ref="arXiv:2605.10759 (Reinforce Adjoint Matching)",
        ),
        "awm": Implementation(
            "bridge_grpo.methods.forward_matching:AWM",
            "planned",
            ref="arXiv:2509.25050 (Advantage Weighted Matching)",
        ),
        "best_of_n": Implementation(
            "bridge_grpo.methods.steering:BestOfN",
            "planned",
            ref="arXiv:2501.09732 (inference-time search)",
        ),
        "smc_steering": Implementation(
            "bridge_grpo.methods.steering:SMCSteering",
            "planned",
            ref="arXiv:2605.25123, arXiv:2610.02538",
        ),
        "umbrella_grpo": Implementation(
            "bridge_grpo.methods.umbrella_grpo:UmbrellaGRPO",
            "planned",
            ref="Umbrella_RL_2D.md, section 5; arXiv:2411.14117",
        ),
    },
    "reference": {
        "chain_tilt": Implementation(
            "bridge_grpo.reference.kolmogorov:ChainTilt",
            "stub",
            "notebooks/Bridge_GRPO_Kolmogorov.ipynb",
            "preprint 4.1",
        ),
        "pde_tilt": Implementation(
            "bridge_grpo.reference.kolmogorov:PDETilt",
            "stub",
            "notebooks/Bridge_GRPO_Kolmogorov.ipynb",
            "preprint 4.1",
        ),
        "gaussian_class": Implementation(
            "bridge_grpo.reference.gaussian_class:GaussianClass",
            "planned",
            ref="Umbrella_RL_2D.md, section 4",
        ),
    },
}


def implementation(group: str, name: str) -> Implementation:
    try:
        return IMPLEMENTATIONS[group][name]
    except KeyError:
        known = sorted(IMPLEMENTATIONS.get(group, {}))
        raise ConfigError(f"no implementation registered for {group} '{name}'; registered: {known}") from None


def load(group: str, name: str):
    """Import and return the implementation of ``name``."""
    entry = implementation(group, name)
    if entry.status == "planned":
        raise NotImplementedError(f"{group}:{name} is planned, not implemented ({entry.ref})")
    module_name, attribute = entry.target.split(":")
    return getattr(importlib.import_module(module_name), attribute)
