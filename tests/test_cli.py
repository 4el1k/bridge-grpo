"""CLI plan / run / validate and the summary script, on temporary run directories inside the repo."""

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

from bridge_grpo import cli
from bridge_grpo.io import dump_json

SCRATCH = Path(__file__).resolve().parents[1] / ".scratch"


def summarize_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "summarize.py"
    spec = importlib.util.spec_from_file_location("summarize", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def call(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


class ScratchCase(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=SCRATCH)
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()


class CliTest(ScratchCase):
    def test_plan_and_dry_run(self):
        code, out, _ = call(["plan", "--experiment", "01_smooth_am_vs_grpo"])
        self.assertEqual(code, 0)
        self.assertIn("bridge_grpo_seed42", out)
        self.assertEqual(call(["run", "--experiment", "01_smooth_am_vs_grpo", "--dry-run"])[0], 0)

    def test_run_refuses_while_implementations_are_stubs(self):
        code, _, err = call(["run", "--experiment", "02_step_bridge_grpo"])
        self.assertEqual(code, 2)
        self.assertIn("not runnable yet", err)

    def test_missing_implementations_name_their_source(self):
        code, _, err = call(["run", "--experiment", "09_umbrella_grpo_rare"])
        self.assertEqual(code, 2)
        self.assertIn("[planned] see Umbrella_RL_2D.md", err)
        self.assertIn("[stub] port from notebooks/", err)
        code, _, err = call(["reference", "--solver", "gaussian_class"])
        self.assertEqual(code, 2)
        self.assertIn("see Umbrella_RL_2D.md", err)

    def test_errors_are_reported_not_raised(self):
        self.assertEqual(call(["plan", "--experiment", "nope"])[0], 1)
        self.assertEqual(call(["plan", "--experiment", "01_smooth_am_vs_grpo", "--method", "nope"])[0], 1)

    def _run_dir(self, name, metrics):
        directory = self.root / name
        directory.mkdir()
        dump_json(directory / "metrics.json", metrics)
        return directory

    def test_validate_reproducible(self):
        first = self._run_dir("first", {"J": 0.03714, "eta": 0.7688, "train_seconds": 24.2})
        second = self._run_dir("second", {"J": 0.0374, "eta": 0.7690, "train_seconds": 25.0})
        code, out, _ = call(["validate", "--original", str(first), "--rerun", str(second)])
        self.assertEqual(code, 0)
        self.assertIn("REPRODUCIBLE", out)
        report = (second / "validation_report.md").read_text(encoding="utf-8")
        for expected in (
            "## Material Passport",
            "Origin Skill: experiment-agent",
            "Verification Status: VERIFIED",
            "Version Label: validation_v1",
        ):
            self.assertIn(expected, report)

    def test_validate_mismatch(self):
        first = self._run_dir("first", {"J": 0.03714})
        second = self._run_dir("second", {"J": 0.0400})
        code, _, _ = call(["validate", "--original", str(first), "--rerun", str(second), "--determinism", "deterministic"])
        self.assertEqual(code, 1)
        report = (second / "validation_report.md").read_text(encoding="utf-8")
        self.assertIn("Verification Status: UNVERIFIED", report)
        self.assertIn("NOT_REPRODUCIBLE", report)


class SummarizeTest(ScratchCase):
    def test_table(self):
        runs = {
            "bridge_grpo_seed42": {"J": 0.03714, "eta": 0.7688},
            "doob_euler_seed42": {"J": 0.04443, "eta": 0.8888},
        }
        for name, metrics in runs.items():
            dump_json(self.root / name / "metrics.json", metrics)
        module = summarize_script()
        table = module.render(module.collect(self.root), ["J", "eta"])
        self.assertIn("| bridge_grpo_seed42 | 0.03714 | 0.7688 |", table)
        self.assertIn("| doob_euler_seed42 | 0.04443 | 0.8888 |", table)


if __name__ == "__main__":
    unittest.main()
