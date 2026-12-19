"""Zero-drift toy of the Gaussian policy class. No torch needed."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np


def toy_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "gaussian_class_toy.py"
    spec = importlib.util.spec_from_file_location("gaussian_class_toy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GaussianClassToyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.toy = toy_script()

    def optimum(self, n_steps, radius=0.35, success_reward=5.0, distance=1.34):
        return self.toy.gaussian_class_optimum(
            n_steps, radius, success_reward, distance, nodes=701, shifts=401, quadrature=15
        )

    def test_one_step_from_the_centre_is_the_ceiling(self):
        value, hit = self.optimum(1, distance=0.0)
        self.assertAlmostEqual(hit, self.toy.one_step_ceiling(0.35, 1), places=6)
        self.assertAlmostEqual(value, 5.0 * hit, places=6)

    def test_class_optimum_lies_between_the_base_and_the_tilt(self):
        p_base = float(self.toy.base_hit(1.34, 0.35))
        j_star, q_star = self.toy.tilt_optimum(p_base, 5.0)
        previous = 5.0 * p_base
        for n_steps in (5, 10, 20, 40):
            value, hit = self.optimum(n_steps)
            self.assertGreater(value, previous)
            self.assertLess(value, j_star)
            self.assertLess(hit, q_star)
            previous = value

    def test_start_distance_inverts_the_base_hit(self):
        distance = self.toy.start_distance(1e-4, 0.35)
        self.assertAlmostEqual(float(self.toy.base_hit(distance, 0.35)), 1e-4, places=9)
        with self.assertRaises(ValueError):
            self.toy.start_distance(0.5, 0.35)

    def test_disk_area_ratio(self):
        ratio = self.toy.disk_area_ratio(120, -6.0, 6.0, (1.4, 1.4), 0.22)
        self.assertAlmostEqual(ratio, 16 * 0.1**2 / (np.pi * 0.22**2), places=9)


if __name__ == "__main__":
    unittest.main()
