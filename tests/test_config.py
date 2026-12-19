"""Config groups, experiment matrices and the registry. No torch needed."""

import unittest
from pathlib import Path

from bridge_grpo.config import ConfigError, ConfigStore, deep_merge, load_experiment
from bridge_grpo.registry import IMPLEMENTATIONS, STATUSES, load

GROUPS = ("bridge", "controller", "reward", "method", "train", "eval", "reference", "experiment")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


class ConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = ConfigStore()

    def test_every_group_loads(self):
        for group in GROUPS:
            self.assertTrue(self.store.table(group), group)

    def test_every_experiment_resolves_and_has_a_plan(self):
        experiments = self.store.table("experiment")
        self.assertEqual(len(experiments), 9)
        for name in experiments:
            spec, runs = load_experiment(self.store, name)
            self.assertEqual(spec["name"], name)
            self.assertTrue(runs, name)
            self.assertTrue((repo_root() / spec["plan"]).is_file(), name)
            for run in runs:
                self.assertEqual(run.results_dir(repo_root()).name, run.run_id)

    def test_seeds_and_run_ids(self):
        _, runs = load_experiment(self.store, "03_seeds_pairwise_ci")
        self.assertEqual(len(runs), 25)
        self.assertEqual(runs[0].seed, 42)
        self.assertIn("bridge_grpo_step_seed46", {run.run_id for run in runs})
        self.assertEqual(len({run.fingerprint() for run in runs}), len(runs))

    def test_overrides_are_merged_and_strict(self):
        _, runs = load_experiment(self.store, "06_am_sigmoid_surrogate")
        k5 = next(run for run in runs if run.run_id == "adjoint_matching_k5_seed42")
        self.assertEqual((k5.train_reward["name"], k5.train_reward["k"]), ("sigmoid_surrogate", 5))
        self.assertEqual(k5.reward["name"], "step_quadrant")  # evaluation stays on the true reward
        with self.assertRaises(ConfigError):
            deep_merge({"a": {"b": 1}}, {"a": {"c": 2}})

    def test_experiment_wide_overrides_apply_to_every_run(self):
        _, runs = load_experiment(self.store, "03_seeds_pairwise_ci")
        self.assertTrue(all(run.eval["n_test_starts"] == 100000 for run in runs))

    def test_unknown_names_are_errors(self):
        with self.assertRaises(ConfigError):
            self.store.get("method", "nope")
        with self.assertRaises(ConfigError):
            load_experiment(self.store, "nope")


class RegistryTest(unittest.TestCase):
    def test_configs_and_registry_agree(self):
        store = ConfigStore()
        for group in ("reward", "method", "reference"):
            self.assertEqual(set(store.table(group)), set(IMPLEMENTATIONS[group]), group)

    def test_stub_targets_import_and_planned_ones_refuse(self):
        for group, entries in IMPLEMENTATIONS.items():
            for name, entry in entries.items():
                self.assertIn(entry.status, STATUSES)
                if entry.status == "planned":
                    with self.assertRaises(NotImplementedError):
                        load(group, name)
                elif entry.status == "stub":
                    load(group, name)


if __name__ == "__main__":
    unittest.main()
