"""Render the documents of the ARS experiment-agent in its output formats.

Formats follow ``experiment-agent/templates/output_formats.md`` (Material Passport, ARS
Schema 9)::

    Experiment Result   run mode       exp_result_v1
    Validation Report   validate mode  validation_v1

Verification status follows ``references/ars_integration_guide.md``: a run result is
``UNVERIFIED``; a validation report is ``VERIFIED`` only after a successful reproducibility
re-run. The report written here covers the reproducibility section only: statistical
interpretation and the 11-fallacy scan are not performed, so a failed or partial check
stays ``UNVERIFIED`` instead of ``ANALYZED``.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

from bridge_grpo.io import utc_now
from bridge_grpo.repro import REPRODUCIBLE, Determinism, FileComparison, MetricComparison

VERSION_LABELS = {"plan": "code_plan_v1", "run": "exp_result_v1", "validate": "validation_v1"}
UNVERIFIED = "UNVERIFIED"
VERIFIED = "VERIFIED"


def material_passport(
    mode: str,
    verification_status: str,
    origin_date: str | None = None,
    extra: Mapping[str, str] | None = None,
) -> list[str]:
    """Header block shared by every ARS experiment-agent document."""
    lines = [
        "## Material Passport",
        "",
        "- Origin Skill: experiment-agent",
        f"- Origin Mode: {mode}",
        f"- Origin Date: {origin_date or utc_now()}",
        f"- Verification Status: {verification_status}",
        f"- Version Label: {VERSION_LABELS[mode]}",
    ]
    lines += [f"- {key}: {value}" for key, value in (extra or {}).items()]
    return lines


def _number(value: float | int | None) -> str:
    return "—" if value is None else f"{value:.6g}"


def experiment_result_md(
    *,
    run_id: str,
    command: str,
    working_directory: str,
    status: str,
    duration: float,
    exit_code: int,
    output_files: Mapping[str, int],
    summary: str,
    anomalies: Sequence[str] = (),
    experiment: str = "",
    origin_date: str | None = None,
) -> str:
    """Experiment Result of one run (``exp_result_v1``); the status is always UNVERIFIED."""
    lines = material_passport("run", UNVERIFIED, origin_date)
    lines += [
        "",
        "## Experiment Result",
        "",
        f"- **ID**: {run_id}",
        "- **Type**: training",
        f"- **Experiment**: {experiment}",
        f"- **Status**: {status}",
        f"- **Command**: `{command}`",
        f"- **Working Directory**: `{working_directory}`",
        f"- **Duration**: {duration:.1f} s",
        f"- **Exit Code**: {exit_code}",
        "",
        "### Output Files",
        "",
        "| File | Size |",
        "|------|------|",
        *(f"| {name} | {size} |" for name, size in sorted(output_files.items())),
        "",
        "### Output Summary",
        "",
        summary,
        "",
        "### Anomalies Detected",
        "",
    ]
    lines += [f"- {anomaly}" for anomaly in anomalies] or ["None"]
    lines.append("")
    return "\n".join(lines)


def validation_report_md(
    *,
    source: str,
    determinism: Determinism,
    metric_rows: Iterable[MetricComparison],
    file_rows: Iterable[FileComparison] = (),
    result: str,
    warnings: Sequence[tuple[str, str, str]] = (),
    origin_date: str | None = None,
    extra_passport: Mapping[str, str] | None = None,
) -> str:
    """Validation Report (``validation_v1``) for a reproducibility re-run.

    ``result`` is the verdict of :func:`bridge_grpo.repro.verdict`. The statistical sections
    are rendered as not assessed: they need the judgement of validate mode, not a script.
    """
    metrics, files = list(metric_rows), list(file_rows)
    status = VERIFIED if result == REPRODUCIBLE else UNVERIFIED
    lines = material_passport("validate", status, origin_date, extra_passport)
    lines += [
        "",
        "## Validation Report",
        "",
        f"- **Source**: {source}",
        "- **Overall Confidence**: NOT_ASSESSED — statistical interpretation not run "
        "(automated reproducibility check only)",
        "",
        "### Statistical Findings",
        "",
        "| Metric | Test | Value | Effect Size | Confidence |",
        "|--------|------|-------|-------------|------------|",
        "| (not assessed) | — | — | — | — |",
        "",
        "### Warnings",
        "",
        "| Type | Detail | Affected |",
        "|------|--------|----------|",
        *(f"| {kind} | {detail} | {affected} |" for kind, detail, affected in warnings),
        "| NOTE | 11-fallacy scan not run | all |",
        "",
        "### Fallacy Scan",
        "",
        "- **Coverage**: 0/11 fallacy types checked",
        "",
        "| Fallacy | Severity | Detail | Recommendation |",
        "|---------|----------|--------|----------------|",
        "| (not assessed) | NOTE | automated reproducibility check only | run validate mode interactively |",
        "",
        "### Reproducibility",
        "",
        f"- **Method**: re-run {determinism.value}",
        f"- **Verdict**: {result}",
        "",
        "| Metric | Original | Re-run | Diff | Status |",
        "|--------|----------|--------|------|--------|",
        *(
            f"| {row.name} | {_number(row.original)} | {_number(row.rerun)} | {_number(row.diff)} | {row.status} |"
            for row in metrics
        ),
        "",
        "Output files:",
        "",
        "| File | Original size | Re-run size | Status |",
        "|------|---------------|-------------|--------|",
        *(f"| {row.name} | {row.original_size} | {row.rerun_size} | {row.status} |" for row in files),
        "",
    ]
    return "\n".join(lines)
