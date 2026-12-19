"""Aggregate the runs of an experiment into a Markdown table (cf. preprint Tables 1-2).

    uv run python scripts/summarize.py --experiment 01_smooth_am_vs_grpo
    uv run python scripts/summarize.py --results experiments/01_smooth_am_vs_grpo/results --metrics reward kl J se_J eta

Numeric leaves of every ``<run>/metrics.json`` are flattened (``a.b`` keys). A requested
column matches a key exactly or as its last segment.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bridge_grpo.config import find_repo_root
from bridge_grpo.io import read_json
from bridge_grpo.repro import flatten_scalars

DASH = "—"


def collect(results_dir: Path) -> dict[str, dict[str, float]]:
    rows = {}
    for metrics_path in sorted(Path(results_dir).glob("*/metrics.json")):
        rows[metrics_path.parent.name] = flatten_scalars(read_json(metrics_path))
    return rows


def _pick(row: dict[str, float], column: str):
    if column in row:
        return row[column]
    candidates = [value for key, value in row.items() if key.endswith(f".{column}")]
    return candidates[0] if len(candidates) == 1 else None


def render(rows: dict[str, dict[str, float]], metrics: list[str] | None = None) -> str:
    columns = list(metrics) if metrics else sorted({key for row in rows.values() for key in row})
    lines = ["| run_id | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    for run_id, row in sorted(rows.items()):
        cells = []
        for column in columns:
            value = _pick(row, column)
            cells.append(DASH if value is None else f"{value:.6g}")
        lines.append(f"| {run_id} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--experiment", help="name of an experiment; results are read from experiments/<name>/results")
    parser.add_argument("--results", type=Path, help="results directory (alternative to --experiment)")
    parser.add_argument("--metrics", nargs="*", help="columns; default: every numeric key found")
    args = parser.parse_args(argv)
    results = args.results or find_repo_root() / "experiments" / (args.experiment or "") / "results"
    if not args.experiment and not args.results:
        parser.error("give --experiment or --results")
    rows = collect(results)
    if not rows:
        print(f"no metrics.json below {results}", file=sys.stderr)
        return 1
    print(render(rows, args.metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main())
