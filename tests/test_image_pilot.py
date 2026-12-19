"""Formulas and shapes of the image pilot; skipped when torch is not installed."""

import math
import unittest

try:
    import torch
except ImportError:
    torch = None

from bridge_grpo.config import ConfigStore


@unittest.skipIf(torch is None, "torch is not installed")
class ImagePilotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.store = ConfigStore()

    def test_log_ratio_matches_gaussian_densities(self):
        from bridge_grpo.bridges.image_bridge import log_ratio_and_kl

        dt, u = 1 / 30, torch.randn(5, 1, 4, 4, dtype=torch.float64)
        action = dt * u + math.sqrt(dt) * torch.randn_like(u)
        density = lambda mean: torch.distributions.Normal(mean, math.sqrt(dt)).log_prob(action).sum((1, 2, 3))  # noqa: E731
        ratio, kl = log_ratio_and_kl(u, action, dt)
        torch.testing.assert_close(ratio, density(dt * u) - density(0 * u))
        torch.testing.assert_close(kl, (dt * u).square().sum((1, 2, 3)) / (2 * dt))

    def test_binary_optimum_matches_enumeration(self):
        from bridge_grpo.image_trainer import optimal_success, optimal_value

        p, beta = torch.tensor([0.05, 0.3, 0.9], dtype=torch.float64), 0.2
        q = optimal_success(p, beta)
        kl = q * (q / p).log() + (1 - q) * ((1 - q) / (1 - p)).log()
        torch.testing.assert_close(optimal_value(p, beta), q - beta * kl)
        grid = torch.linspace(1e-4, 1 - 1e-4, 20001, dtype=torch.float64)[:, None]
        values = grid - beta * (grid * (grid / p).log() + (1 - grid) * ((1 - grid) / (1 - p)).log())
        torch.testing.assert_close(values.max(0).values, optimal_value(p, beta), atol=1e-6, rtol=0)

    def test_advantages_are_leave_one_out(self):
        from bridge_grpo.methods.bridge_grpo import BridgeGRPO

        config = self.store.get("method", "bridge_grpo")
        reward, ratio = torch.rand(8), torch.randn(3, 8)
        advantage = BridgeGRPO(config, 0.5).advantages(reward, ratio, 4)
        returns = torch.stack([reward - 0.5 * ratio[n:].sum(0) for n in range(3)])
        others = [1, 2, 3]
        torch.testing.assert_close(advantage[:, 0], returns[:, 0] - returns[:, others].mean(1))

    def test_zero_controller_reproduces_the_base_bridge(self):
        from bridge_grpo.bridges.image_bridge import ImageBridge, digit_classifier
        from bridge_grpo.bridges.unet import UNet
        from bridge_grpo.image_trainer import build_controller

        config = dict(self.store.get("bridge", "mnist_2to3"), n_steps=4)
        bridge = ImageBridge(config, UNet(1, 1, 8, [1, 2]), digit_classifier(), torch.device("cpu"))
        controller = build_controller(self.store.get("controller", "unet_small_zero"), bridge.device)
        x0 = torch.randn(2, 1, 32, 32)
        base = bridge.rollout(x0, None, torch.Generator().manual_seed(1))
        tuned = bridge.rollout(x0, controller, torch.Generator().manual_seed(1))
        torch.testing.assert_close(base.end, tuned.end)
        self.assertEqual(tuned.kl.abs().max().item(), 0.0)
        self.assertEqual(tuple(tuned.x.shape), (3, 2, 1, 32, 32))


if __name__ == "__main__":
    unittest.main()
