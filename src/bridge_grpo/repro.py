"""Reproducibility comparison, following the ARS experiment-agent protocol.

Source: ``experiment-agent/references/reproducibility_protocol.md`` (v1.0). Numeric metrics
are compared with the symmetric relative difference

    abs(original - rerun) / max(abs(original), abs(rerun), epsilon),    epsilon = 1e-12,

against a tolerance that depends on the determinism class of the experiment::

    deterministic          exact match (difference must be 0)
    stochastic             relative difference < 5 %
    environment_sensitive  relative difference < 10 %

Timing metrics are never compared. Output files are compared by presence and size
(exact / 10 % / 20 %). A missing metric or file never passes silently.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable, Mapping

from bridge_grpo.io import file_sizes

EPSILON = 1e-12


class Determinism(str, Enum):
    DETERMINISTIC = "deterministic"
    STOCHASTIC = "stochastic"
    ENVIRONMENT_SENSITIVE = "environment_sensitive"


DEFAULT_TOLERANCE = {
    Determinism.DETERMINISTIC: 0.0,
    Determinism.STOCHASTIC: 0.05,
    Determinism.ENVIRONMENT_SENSITIVE: 0.10,
}
FILE_SIZE_TOLERANCE = {
    Determinism.DETERMINISTIC: 0.0,
    Determinism.STOCHASTIC: 0.10,
    Determinism.ENVIRONMENT_SENSITIVE: 0.20,
}
TIMING_MARKERS = ("time", "timing", "seconds", "duration")

MATCH = "MATCH"
WITHIN_TOLERANCE = "WITHIN_TOLERANCE"
MISMATCH = "MISMATCH"
MISSING = "MISSING"
SKIPPED_TIMING = "SKIPPED_TIMING"

SIZE_MATCH = "MATCH"
SIZE_MISMATCH = "SIZE_MISMATCH"
FILE_MISSING = "MISSING"
FILE_EXTRA = "EXTRA"

REPRODUCIBLE = "REPRODUCIBLE"
PARTIALLY_REPRODUCIBLE = "PARTIALLY_REPRODUCIBLE"
NOT_REPRODUCIBLE = "NOT_REPRODUCIBLE"
CANNOT_VERIFY = "CANNOT_VERIFY"


def is_timing_metric(name: str) -> bool:
    leaf = name.rsplit(".", 1)[-1].lower()
    return any(marker in leaf for marker in TIMING_MARKERS)


def flatten_scalars(metrics: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    """Numeric leaves of a nested metrics mapping with dotted keys; lists are skipped."""
    out: dict[str, float] = {}
    for key, value in metrics.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            out[path] = float(value)
        elif isinstance(value, Mapping):
            out.update(flatten_scalars(value, path))
    return out


def relative_difference(original: float, rerun: float) -> float:
    return abs(original - rerun) / max(abs(original), abs(rerun), EPSILON)


@dataclass(frozen=True)
class MetricComparison:
    name: str
    original: float | None
    rerun: float | None
    diff: float | None
    relative_difference: float | None
    status: str


@dataclass(frozen=True)
class FileComparison:
    name: str
    original_size: int | None
    rerun_size: int | None
    status: str


def compare_metrics(
    original: Mapping[str, Any],
    rerun: Mapping[str, Any],
    determinism: Determinism,
    threshold: float | None = None,
) -> list[MetricComparison]:
    """Compare every numeric leaf of two metrics mappings."""
    tolerance = DEFAULT_TOLERANCE[determinism] if threshold is None else float(threshold)
    before, after = flatten_scalars(original), flatten_scalars(rerun)
    rows: list[MetricComparison] = []
    for name in sorted(set(before) | set(after)):
        if is_timing_metric(name):
            rows.append(MetricComparison(name, before.get(name), after.get(name), None, None, SKIPPED_TIMING))
            continue
        if name not in before or name not in after:
            rows.append(MetricComparison(name, before.get(name), after.get(name), None, None, MISSING))
            continue
        diff = abs(before[name] - after[name])
        relative = relative_difference(before[name], after[name])
        if determinism is Determinism.DETERMINISTIC:
            status = MATCH if diff == 0.0 else MISMATCH
        elif relative == 0.0:
            status = MATCH
        else:
            status = WITHIN_TOLERANCE if relative < tolerance else MISMATCH
        rows.append(MetricComparison(name, before[name], after[name], diff, relative, status))
    return rows


def compare_output_files(
    original_dir: Path, rerun_dir: Path, determinism: Determinism
) -> list[FileComparison]:
    """Compare output files by presence and size."""
    tolerance = FILE_SIZE_TOLERANCE[determinism]
    before, after = file_sizes(original_dir), file_sizes(rerun_dir)
    rows: list[FileComparison] = []
    for name in sorted(set(before) | set(after)):
        size_before, size_after = before.get(name), after.get(name)
        if size_before is None:
            status = FILE_EXTRA
        elif size_after is None:
            status = FILE_MISSING
        else:
            relative = abs(size_before - size_after) / max(size_before, size_after, EPSILON)
            status = SIZE_MATCH if relative == 0.0 or (tolerance and relative < tolerance) else SIZE_MISMATCH
        rows.append(FileComparison(name, size_before, size_after, status))
    return rows


def verdict(
    metric_rows: Iterable[MetricComparison],
    file_rows: Iterable[FileComparison] = (),
    primary: Iterable[str] = (),
) -> str:
    """One of REPRODUCIBLE / PARTIALLY_REPRODUCIBLE / NOT_REPRODUCIBLE / CANNOT_VERIFY.

    Without ``primary`` every compared metric counts as primary, so any MISMATCH gives
    NOT_REPRODUCIBLE. With ``primary`` a metric is primary when its name equals an entry
    or ends with ``.<entry>``; problems outside the primary metrics, a missing metric or a
    differing output file give PARTIALLY_REPRODUCIBLE.
    """
    metrics = list(metric_rows)
    files = list(file_rows)
    if not any(row.status in (MATCH, WITHIN_TOLERANCE, MISMATCH) for row in metrics):
        return CANNOT_VERIFY

    def is_primary(row: MetricComparison) -> bool:
        return not primary or any(row.name == name or row.name.endswith(f".{name}") for name in primary)

    if any(row.status == MISMATCH and is_primary(row) for row in metrics):
        return NOT_REPRODUCIBLE
    problems = [row for row in metrics if row.status in (MISMATCH, MISSING)]
    problems += [row for row in files if row.status != SIZE_MATCH]
    return PARTIALLY_REPRODUCIBLE if problems else REPRODUCIBLE
