"""Run directories, manifests and environment capture.

A run directory ``experiments/<experiment>/results/<run_id>/`` holds::

    config.json            manifest: resolved config, fingerprint, command, git commit, environment
    metrics.json           final metrics (written by the trainer)
    trace.json             learning curve on the training batches
    experiment_result.md   ARS Experiment Result (exp_result_v1)
    validation_report.md   ARS Validation Report (validation_v1), written by ``validate``

Results are never overwritten: a second execution of the same run goes to a new directory.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bridge_grpo.config import RunSpec

TRACKED_PACKAGES = ("torch", "numpy", "scipy", "matplotlib", "PyYAML")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def file_sizes(directory: Path) -> dict[str, int]:
    """Relative path -> size in bytes, for every file below ``directory``."""
    return {str(p.relative_to(directory)): p.stat().st_size for p in sorted(directory.rglob("*")) if p.is_file()}


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_info() -> dict[str, Any]:
    """Versions and hardware of the current interpreter; torch details only if torch imports."""
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {name: _package_version(name) for name in TRACKED_PACKAGES},
    }
    try:
        import torch
    except ImportError:
        info["torch"] = None
    else:
        mps = getattr(torch.backends, "mps", None)
        info["torch"] = {
            "threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(),
            "mps_available": bool(mps is not None and mps.is_available()),
        }
    return info


def git_commit(repo_root: Path) -> str | None:
    """HEAD commit of the repository, or None when it is not a git checkout."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return completed.stdout.strip() or None


def prepare_run_dir(results_root: Path, run_id: str) -> Path:
    """Create ``results_root/<run_id>``; refuse when it already holds results."""
    run_dir = results_root / run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"run directory is not empty: {run_dir}; results are never overwritten")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_manifest(run_dir: Path, run: RunSpec, command: str, repo_root: Path) -> Path:
    """Write ``config.json``: everything needed to tell this run apart from any other."""
    manifest = {
        "origin_date": utc_now(),
        "experiment": run.experiment,
        "run_id": run.run_id,
        "fingerprint": run.fingerprint(),
        "command": command,
        "working_directory": str(repo_root),
        "git_commit": git_commit(repo_root),
        "environment": environment_info(),
        "resolved_config": run.resolved(),
    }
    path = run_dir / "config.json"
    dump_json(path, manifest)
    return path
