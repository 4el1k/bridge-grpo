"""Optimum of the Gaussian policy class on a zero-drift toy (Umbrella_RL_2D.md, section 4).

    uv run python scripts/gaussian_class_toy.py
    uv run python scripts/gaussian_class_toy.py --n-steps 40 --radius 0.35 --success-reward 15 --p-base 1e-4

The base process is a 2-D Brownian motion on [0, 1] without drift. The reward is
R(x) = c 1{|x| <= r}. Each policy action is N(h u, h I) with h = 1 / N, so only the mean is
free. The problem is radial, and the Bellman recursion runs on the distance to the disk centre:

    W(y) = E V_{n+1}(y + sqrt(h) xi),    V_n(x) = max_y W(y) - beta |y - x|^2 / (2 h)

The table compares the result with the optimum over all path measures:

    J* = beta log Z,    q* = exp(c / beta) p / Z,    Z = 1 + (exp(c / beta) - 1) p

Defaults for r and c come from configs/reward/rare_disk.yaml, the grid of the disk area table
from configs/reference/chain_tilt.yaml. The disk area table always uses the disk of rare_disk.yaml.
These are numbers of the toy, not of the trained bridge.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.stats import ncx2

from bridge_grpo.config import ConfigStore


def one_step_ceiling(radius: float, n_steps: int) -> float:
    """Largest probability that one action N(mean, I / n_steps) lands in the disk."""
    return float(-np.expm1(-(radius**2) * n_steps / 2))


def base_hit(distance, radius: float):
    """Probability that the base process hits the disk from a start at ``distance``."""
    return ncx2.cdf(radius**2, 2, np.square(distance))


def start_distance(p_base: float, radius: float) -> float:
    """Distance from the disk centre at which the base process hits with probability ``p_base``."""
    if not 0 < p_base < base_hit(0.0, radius):
        raise ValueError(f"p_base must lie in (0, {base_hit(0.0, radius):.4g}) for radius {radius}")
    return brentq(lambda distance: base_hit(distance, radius) - p_base, 0.0, 12.0)


def tilt_optimum(p_base: float, success_reward: float, beta: float = 1.0) -> tuple[float, float]:
    """``(J*, q*)`` over all path measures for one start."""
    z = 1 + np.expm1(success_reward / beta) * p_base
    return float(beta * np.log(z)), float(np.exp(success_reward / beta) * p_base / z)


def gaussian_class_optimum(
    n_steps: int,
    radius: float,
    success_reward: float,
    distance: float,
    beta: float = 1.0,
    nodes: int = 1001,
    shifts: int = 1601,
    quadrature: int = 21,
) -> tuple[float, float]:
    """``(J, hit probability)`` of the best Gaussian policy for a start at ``distance``."""
    h = 1 / n_steps
    noise = np.sqrt(h)
    r = np.linspace(0, max(7.0, distance + 3.0), nodes)
    z, weight = np.polynomial.hermite_e.hermegauss(quadrature)
    weight = weight / weight.sum()
    # The distance depends on |z2| only, so half of the symmetric nodes is enough.
    half = z >= -1e-12
    half_weight = weight[half] * np.where(z[half] > 1e-12, 2.0, 1.0)
    z1, z2 = (axis.ravel() for axis in np.meshgrid(z, z[half]))
    weights = np.outer(half_weight, weight).ravel()
    after_noise = np.minimum(np.hypot(r[:, None] + noise * z1, noise * z2), r[-1])

    # A step gains at most c, so a shift longer than sqrt(2 h c / beta) never pays off.
    shift = np.linspace(-1, 1, shifts) * np.sqrt(2 * h * success_reward / beta)
    target = np.minimum(np.abs(r[:, None] + shift), r[-1])
    cost = beta * shift**2 / (2 * h)

    hit = np.zeros_like(r)
    near = r < radius + 9 * noise
    hit[near] = ncx2.cdf(radius**2 / h, 2, r[near] ** 2 / h)
    value_next, hit_next = success_reward * hit, hit
    rows = np.arange(nodes)
    for step in range(n_steps):
        gain = CubicSpline(r, value_next)(target) - cost
        best = gain.argmax(axis=1)
        value = gain[rows, best]
        hit = CubicSpline(r, hit_next)(target[rows, best])
        if step < n_steps - 1:
            value_next = CubicSpline(r, value)(after_noise) @ weights
            hit_next = CubicSpline(r, hit)(after_noise) @ weights
    return float(CubicSpline(r, value)(distance)), float(CubicSpline(r, hit)(distance))


def disk_area_ratio(n: int, lo: float, hi: float, center, radius: float) -> float:
    """Area of the cells whose centre is in the disk, divided by the exact disk area."""
    cell = (hi - lo) / n
    axis = lo + cell * (np.arange(n) + 0.5)
    x, y = np.meshgrid(axis, axis)
    inside = np.hypot(x - center[0], y - center[1]) <= radius
    return float(inside.sum() * cell**2 / (np.pi * radius**2))


def _row(case: tuple[int, float, float, float, float]) -> str:
    n_steps, radius, success_reward, p_base, beta = case
    j_star, q_star = tilt_optimum(p_base, success_reward, beta)
    distance = start_distance(p_base, radius)
    j_class, hit = gaussian_class_optimum(n_steps, radius, success_reward, distance, beta)
    j_base = success_reward * p_base
    share = (j_class - j_base) / (j_star - j_base)
    return (
        f"| {n_steps} | {radius:g} | {success_reward:g} | {p_base:g} | {one_step_ceiling(radius, n_steps):.3f} "
        f"| {j_base:.4f} | {j_class:.4f} | {j_star:.4f} | {share:.3f} | {hit:.4f} | {q_star:.4f} |"
    )


def main(argv: list[str] | None = None) -> int:
    store = ConfigStore()
    reward = store.get("reward", "rare_disk")
    grid = store.get("reference", "chain_tilt")["grid"]
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n-steps", type=int, nargs="+", default=[40, 160])
    parser.add_argument("--radius", type=float, nargs="+", default=[reward["radius"]])
    parser.add_argument(
        "--success-reward", type=float, nargs="+", default=[reward["success_reward"]]
    )
    parser.add_argument("--p-base", type=float, nargs="+", default=[0.0098])
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--grid-n", type=int, nargs="+", default=[120, 200, 320])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)

    cases = list(product(args.n_steps, args.radius, args.success_reward, args.p_base, [args.beta]))
    with ProcessPoolExecutor(min(args.workers, len(cases))) as pool:
        rows = list(pool.map(_row, cases))
    print(
        "| N | r | c | p_base | one-step ceiling | J_base | J_class | J* | share | hit_class | q* |"
    )
    print("|---|" + "---|" * 10)
    print("\n".join(rows))
    print(f"\n| grid n | disk area / exact (r = {reward['radius']:g}) |\n|---|---|")
    for n in args.grid_n:
        ratio = disk_area_ratio(n, grid["lo"], grid["hi"], reward["center"], reward["radius"])
        print(f"| {n} | {ratio:.4f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
