"""Configuration groups and experiment matrices.

Every run is the composition of named configs, one per group::

    configs/
        bridge/        frozen base bridge and its marginals
        controller/    residual controller u_theta
        reward/        terminal rewards R(x)
        method/        estimators (trained) and reference policies (evaluated only)
        train/         budget, optimizer, update protocol
        eval/          test protocol and metrics
        reference/     numerical reference solvers (chain tilt, PDE tilt)
        experiment/    experiment matrices: which runs make up an experiment

One ``*.yaml`` or ``*.json`` file defines one named config and ``name`` must equal the file
stem. An experiment matrix refers to configs by name; :func:`load_experiment` resolves every
name, deep-merges the optional overrides and expands ``runs x seeds`` into :class:`RunSpec`
objects. Run parameters live only in ``configs/``, never in code.

Experiment matrix::

    name: 01_smooth_am_vs_grpo
    bridge: tsbm_toy_8to4
    controller: mlp_64x64_zero
    reward: smooth_tilt          # evaluation reward
    beta: 1.0                    # KL weight of the objective
    train: paper_pilot
    eval: paper_pilot
    reference: [chain_tilt, pde_tilt]
    seeds: [42]                  # or {start: 42, count: 5}
    overrides: {...}             # optional, applied to every run
    runs:
      - method: bridge_grpo
      - method: adjoint_matching
      - method: adjoint_matching
        label: k5                        # run id becomes adjoint_matching_k5_seed42
        reward: step_quadrant            # optional: other evaluation reward
        train_reward: sigmoid_surrogate  # optional: reward used for training
        beta: 0.5
        overrides: {train_reward: {k: 5}}
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

CONFIG_GROUPS = ("bridge", "controller", "reward", "method", "train", "eval", "reference", "experiment")
RUN_ENTRY_KEYS = ("method", "label", "beta", "reward", "train_reward", "overrides")
OVERRIDE_GROUPS = ("bridge", "controller", "reward", "train_reward", "method", "train", "eval")
EXPERIMENT_KEYS = frozenset(
    {
        "name",
        "plan",
        "status",
        "provenance",
        "notes",
        "bridge",
        "controller",
        "reward",
        "beta",
        "train",
        "eval",
        "reference",
        "seeds",
        "overrides",
        "runs",
    }
)
EXPERIMENT_REQUIRED = ("bridge", "controller", "reward", "train", "eval", "seeds", "runs")


class ConfigError(Exception):
    """A config is missing, malformed or inconsistent."""


def find_repo_root(start: Path | None = None) -> Path:
    """Return the nearest directory above ``start`` that holds ``configs/`` and ``src/``."""
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "configs").is_dir() and (candidate / "src").is_dir():
            return candidate
    raise ConfigError(f"no directory with 'configs/' and 'src/' found at or above {here}")


def read_config_file(path: Path) -> dict[str, Any]:
    """Load one YAML or JSON file; the top level must be a mapping."""
    if path.suffix in (".yaml", ".yml"):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    elif path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ConfigError(f"unsupported config format: {path}")
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path}: top level must be a mapping")
    return dict(data)


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any], *, where: str = "") -> dict[str, Any]:
    """Merge ``override`` into a copy of ``base``.

    Nested mappings are merged key by key, any other value replaces the base value. An
    override key that ``base`` does not contain is an error: it would silently do nothing.
    """
    out = dict(base)
    for key, value in override.items():
        path = f"{where}.{key}" if where else str(key)
        if key not in base:
            raise ConfigError(f"override key '{path}' does not exist in the base config")
        current = base[key]
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            out[key] = deep_merge(current, value, where=path)
        else:
            out[key] = value
    return out


def _seeds(spec: Mapping[str, Any]) -> list[int]:
    seeds = spec["seeds"]
    if isinstance(seeds, int):
        return [seeds]
    if isinstance(seeds, Mapping):
        start = int(seeds.get("start", 0))
        return list(range(start, start + int(seeds["count"])))
    return [int(seed) for seed in seeds]


@dataclass(frozen=True)
class RunSpec:
    """One run: method, seed and the fully resolved configs it is composed of."""

    experiment: str
    label: str
    seed: int
    beta: float
    bridge: dict[str, Any]
    controller: dict[str, Any]
    reward: dict[str, Any]  # evaluation reward
    train_reward: dict[str, Any]  # reward the estimator sees; equals `reward` unless stated
    method: dict[str, Any]
    train: dict[str, Any]
    eval: dict[str, Any]
    reference: dict[str, dict[str, Any]]

    @property
    def run_id(self) -> str:
        suffix = f"_{self.label}" if self.label else ""
        return f"{self.method['name']}{suffix}_seed{self.seed}"

    def resolved(self) -> dict[str, Any]:
        return {
            "experiment": self.experiment,
            "run_id": self.run_id,
            "seed": self.seed,
            "beta": self.beta,
            "bridge": self.bridge,
            "controller": self.controller,
            "reward": self.reward,
            "train_reward": self.train_reward,
            "method": self.method,
            "train": self.train,
            "eval": self.eval,
            "reference": self.reference,
        }

    def fingerprint(self) -> str:
        """Short hash of the resolved config: two runs with the same fingerprint are the same run."""
        payload = json.dumps(self.resolved(), sort_keys=True, default=str).encode()
        return hashlib.sha256(payload).hexdigest()[:12]

    def results_dir(self, repo_root: Path) -> Path:
        return repo_root / "experiments" / self.experiment / "results" / self.run_id


class ConfigStore:
    """All config groups of a repository, loaded on first use."""

    def __init__(self, config_root: Path | None = None) -> None:
        self.config_root = Path(config_root).resolve() if config_root else find_repo_root() / "configs"
        self.repo_root = self.config_root.parent
        self._tables: dict[str, dict[str, dict[str, Any]]] = {}

    def table(self, group: str) -> dict[str, dict[str, Any]]:
        """Named configs of one group; keys are config names."""
        if group not in CONFIG_GROUPS:
            raise ConfigError(f"unknown config group '{group}'; expected one of {CONFIG_GROUPS}")
        if group not in self._tables:
            directory = self.config_root / group
            if not directory.is_dir():
                raise ConfigError(f"config group directory not found: {directory}")
            paths = sorted(directory.glob("*.yaml")) + sorted(directory.glob("*.yml"))
            paths += sorted(directory.glob("*.json"))
            table: dict[str, dict[str, Any]] = {}
            for path in paths:
                data = read_config_file(path)
                name = data.get("name", path.stem)
                if name != path.stem:
                    raise ConfigError(f"{path}: 'name' is {name!r}, expected the file stem {path.stem!r}")
                if name in table:
                    raise ConfigError(f"{path}: duplicate config name '{name}'")
                table[name] = data
            self._tables[group] = table
        return self._tables[group]

    def get(self, group: str, name: str) -> dict[str, Any]:
        table = self.table(group)
        if name not in table:
            raise ConfigError(f"unknown {group} config '{name}'; available: {sorted(table)}")
        return table[name]


def load_experiment(store: ConfigStore, name: str) -> tuple[dict[str, Any], list[RunSpec]]:
    """Resolve an experiment matrix into its runs; raises :class:`ConfigError` on any mismatch."""
    spec = store.get("experiment", name)
    unknown = sorted(set(spec) - EXPERIMENT_KEYS)
    if unknown:
        raise ConfigError(f"experiment '{name}': unknown keys {unknown}")
    missing = [key for key in EXPERIMENT_REQUIRED if key not in spec]
    if missing:
        raise ConfigError(f"experiment '{name}': missing keys {missing}")

    references = {ref: store.get("reference", ref) for ref in spec.get("reference", [])}
    seeds = _seeds(spec)
    beta = float(spec.get("beta", 1.0))
    shared_overrides = dict(spec.get("overrides", {}))
    bad_groups = sorted(set(shared_overrides) - set(OVERRIDE_GROUPS))
    if bad_groups:
        raise ConfigError(f"experiment '{name}': overrides may touch {OVERRIDE_GROUPS}, got {bad_groups}")

    runs: list[RunSpec] = []
    seen: set[str] = set()
    for entry in spec["runs"]:
        if isinstance(entry, str):
            entry = {"method": entry}
        if not isinstance(entry, Mapping) or "method" not in entry:
            raise ConfigError(f"experiment '{name}': every run needs a 'method'")
        bad = sorted(set(entry) - set(RUN_ENTRY_KEYS))
        if bad:
            raise ConfigError(f"experiment '{name}', run {dict(entry)!r}: unknown keys {bad}")

        configs = {
            "bridge": store.get("bridge", spec["bridge"]),
            "controller": store.get("controller", spec["controller"]),
            "reward": store.get("reward", entry.get("reward", spec["reward"])),
            "train_reward": store.get("reward", entry.get("train_reward", entry.get("reward", spec["reward"]))),
            "method": store.get("method", entry["method"]),
            "train": store.get("train", spec["train"]),
            "eval": store.get("eval", spec["eval"]),
        }
        # Experiment-wide overrides first, then the run's own; both are strict (unknown keys fail).
        for group, patch in shared_overrides.items():
            configs[group] = deep_merge(configs[group], patch, where=f"{name}.{group}")
        run_overrides = entry.get("overrides", {})
        bad_groups = sorted(set(run_overrides) - set(OVERRIDE_GROUPS))
        if bad_groups:
            raise ConfigError(f"experiment '{name}': overrides may touch {OVERRIDE_GROUPS}, got {bad_groups}")
        for group, patch in run_overrides.items():
            where = f"{name}.{entry['method']}.{group}"
            configs[group] = deep_merge(configs[group], patch, where=where)
        label = entry.get("label", "")
        for seed in seeds:
            run = RunSpec(
                experiment=name,
                label=label,
                seed=seed,
                beta=float(entry.get("beta", beta)),
                reference=references,
                **configs,
            )
            if run.run_id in seen:
                raise ConfigError(f"experiment '{name}': duplicate run id '{run.run_id}'")
            seen.add(run.run_id)
            runs.append(run)
    return spec, runs
