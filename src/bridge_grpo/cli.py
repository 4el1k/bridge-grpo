"""Command line: ``python -m bridge_grpo <command>``.

The commands follow the ARS experiment-agent lifecycle (plan -> run -> validate)::

    plan       resolve an experiment matrix and list its runs; no code is executed
    run        train and evaluate the runs of an experiment (``--dry-run`` only lists them)
    validate   compare two run directories and write ``validation_report.md``
    reference  compute the numerical reference (chain tilt / PDE tilt)     [stub]
    pretrain   pretrain the base bridge and write its checkpoint (image bridges; 2-D is a stub)

Exit codes: 0 success, 1 configuration or file error, 2 nothing executed because
implementations are still stubs.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

from bridge_grpo import repro, report
from bridge_grpo.config import ConfigError, ConfigStore, RunSpec, load_experiment
from bridge_grpo.io import read_json, utc_now
from bridge_grpo.registry import Implementation, implementation

PRETRAIN_SOURCE = "notebooks/TSBM_2D_AM_baseline.ipynb"


def _needed(run: RunSpec) -> list[tuple[str, str, Implementation]]:
    """Implementations a run depends on: (group, config name, implementation)."""
    rows = [
        ("method", run.method["name"], implementation("method", run.method["name"])),
        ("reward", run.reward["name"], implementation("reward", run.reward["name"])),
        ("reward", run.train_reward["name"], implementation("reward", run.train_reward["name"])),
    ]
    rows += [("reference", name, implementation("reference", name)) for name in run.reference]
    return rows


def _status(run: RunSpec) -> str:
    statuses = {entry.status for _, _, entry in _needed(run)}
    return "implemented" if statuses == {"implemented"} else "/".join(sorted(statuses))


def _print_plan(spec: dict, runs: list[RunSpec], repo_root: Path) -> None:
    print(f"experiment : {spec['name']}")
    print(f"status     : {spec.get('status', 'planned')}")
    print(f"plan       : {spec.get('plan', '—')}")
    if spec.get("provenance"):
        print(f"provenance : {spec['provenance']}")
    print(f"runs       : {len(runs)}")
    print()
    print(f"{'run_id':<36} {'seed':>4} {'beta':>5}  {'train reward':<16} {'status':<9} {'fingerprint':<12} results")
    for run in runs:
        relative = run.results_dir(repo_root).relative_to(repo_root)
        reward = run.train_reward["name"]
        print(
            f"{run.run_id:<36} {run.seed:>4} {run.beta:>5g}  {reward:<16} "
            f"{_status(run):<9} {run.fingerprint():<12} {relative}"
        )


def _select(args: argparse.Namespace, runs: list[RunSpec]) -> list[RunSpec]:
    if args.method:
        runs = [run for run in runs if run.method["name"] == args.method]
    if args.seed is not None:
        runs = [run for run in runs if run.seed == args.seed]
    return runs


def cmd_plan(args: argparse.Namespace) -> int:
    store = ConfigStore(args.config_root)
    spec, runs = load_experiment(store, args.experiment)
    runs = _select(args, runs)
    if not runs:
        print("no run selected", file=sys.stderr)
        return 1
    _print_plan(spec, runs, store.repo_root)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    store = ConfigStore(args.config_root)
    spec, runs = load_experiment(store, args.experiment)
    runs = _select(args, runs)
    if not runs:
        print("no run selected", file=sys.stderr)
        return 1
    _print_plan(spec, runs, store.repo_root)
    if args.dry_run:
        print("\n--dry-run: nothing executed")
        return 0

    blockers = set()
    for run in runs:
        blockers.update(entry for _, _, entry in _needed(run) if entry.status != "implemented")
    if blockers:
        print("\nnot runnable yet, implementations missing:", file=sys.stderr)
        for entry in sorted(blockers, key=lambda entry: entry.target):
            print(f"  {entry.target} [{entry.status}] port from {entry.port_from or '(no source recorded)'}",
                  file=sys.stderr)
        return 2

    from bridge_grpo import trainer

    for run in runs:
        print(f"running {run.run_id} ...")
        path = trainer.run(run, store.repo_root, args.command_line)
        print(f"done: {path}")
    return 0


def _recorded_determinism(rerun: Path) -> repro.Determinism:
    """Determinism class recorded in the re-run manifest; stochastic when absent."""
    try:
        manifest = read_json(rerun / "config.json")
        recorded = manifest["resolved_config"]["train"]["reproducibility"]["determinism"]
    except (FileNotFoundError, KeyError, TypeError):
        return repro.Determinism.STOCHASTIC
    return repro.Determinism(recorded)


def cmd_validate(args: argparse.Namespace) -> int:
    original, rerun = Path(args.original), Path(args.rerun)
    determinism = repro.Determinism(args.determinism) if args.determinism else _recorded_determinism(rerun)
    metric_rows = repro.compare_metrics(
        read_json(original / "metrics.json"), read_json(rerun / "metrics.json"), determinism, args.threshold
    )
    file_rows = () if args.skip_files else repro.compare_output_files(original, rerun, determinism)
    result = repro.verdict(metric_rows, file_rows, primary=args.primary or ())
    text = report.validation_report_md(
        source=f"{original} -> {rerun}",
        determinism=determinism,
        metric_rows=metric_rows,
        file_rows=file_rows,
        result=result,
        extra_passport={"Integrity Pass Date": utc_now()},
    )
    out = Path(args.out) if args.out else rerun / "validation_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"{result} ({determinism.value}) -> {out}")
    return 0 if result == repro.REPRODUCIBLE else 1


def _refuse(kind: str, name: str, port_from: str) -> int:
    print(f"{kind} '{name}' is not ported yet; port from {port_from}", file=sys.stderr)
    return 2


def cmd_reference(args: argparse.Namespace) -> int:
    ConfigStore(args.config_root).get("reference", args.solver)
    return _refuse("reference", args.solver, implementation("reference", args.solver).port_from)


def cmd_pretrain(args: argparse.Namespace) -> int:
    store = ConfigStore(args.config_root)
    config = store.get("bridge", args.config)
    if config["kind"] != "image_bridge_matching":
        return _refuse("pretrain", args.config, PRETRAIN_SOURCE)
    from bridge_grpo.bridges import image_bridge

    print(f"done: {image_bridge.pretrain(config, store.repo_root)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m bridge_grpo", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help_text: str, handler) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--config-root", type=Path, default=None, help="configs directory (default: <repo>/configs)")
        sub.set_defaults(handler=handler)
        return sub

    plan = add("plan", "resolve an experiment matrix and list its runs", cmd_plan)
    run = add("run", "train and evaluate the runs of an experiment", cmd_run)
    for sub in (plan, run):
        sub.add_argument("--experiment", required=True)
        sub.add_argument("--method", help="restrict to one method config")
        sub.add_argument("--seed", type=int, help="restrict to one seed")
    run.add_argument("--dry-run", action="store_true", help="list the runs and exit")

    validate = add("validate", "compare two run directories (ARS reproducibility protocol)", cmd_validate)
    validate.add_argument("--original", required=True, help="run directory of the original result")
    validate.add_argument("--rerun", required=True, help="run directory of the re-run")
    validate.add_argument("--out", help="report path (default: <rerun>/validation_report.md)")
    validate.add_argument(
        "--determinism",
        choices=[member.value for member in repro.Determinism],
        help="default: the class recorded in the re-run manifest, else stochastic",
    )
    validate.add_argument("--threshold", type=float, help="override the relative-difference tolerance")
    validate.add_argument("--primary", nargs="*", help="names of the primary metrics, e.g. J eta")
    validate.add_argument("--skip-files", action="store_true", help="do not compare output files")

    reference = add("reference", "compute the numerical reference [stub]", cmd_reference)
    reference.add_argument("--solver", required=True)
    pretrain = add("pretrain", "pretrain the base bridge (image bridges only)", cmd_pretrain)
    pretrain.add_argument("--config", required=True, help="bridge config name")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(arguments)
    args.command_line = shlex.join(["python -m bridge_grpo", *arguments])
    try:
        return args.handler(args)
    except ConfigError as error:
        print(f"config error: {error}", file=sys.stderr)
        return 1
    except (FileNotFoundError, FileExistsError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
