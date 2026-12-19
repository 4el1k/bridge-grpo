"""Проверка политики в симуляторе gym-pusht.

Пример:
    python eval.py pusht_keypoints_dit.pkl --sampler ode --first-seed 100000 --episodes 500
"""

import argparse
import json
import multiprocessing as mp
import time

import numpy as np

SUCCESS = 0.95
OBS_TYPE = {"keypoints": "environment_state_agent_pos", "image": "pixels_agent_pos"}


def _worker(pipe, obs_kind):
    """Держит свою часть сред и исполняет в них куски действий."""
    import cv2
    import gymnasium as gym
    import gym_pusht  # noqa: F401

    cv2.setNumThreads(1)
    envs = {}

    def frame(obs):
        if obs_kind == "image":
            return {"image": obs["pixels"], "state": obs["agent_pos"]}
        return {"environment_state": obs["environment_state"], "state": obs["agent_pos"]}

    while True:
        command, items = pipe.recv()
        if command == "close":
            return
        reply = []
        for index, value in items:
            if command == "reset":
                env = gym.make("gym_pusht/PushT-v0", obs_type=OBS_TYPE[obs_kind])
                obs, _ = env.reset(seed=value)
                envs[index] = {"env": env, "frames": [frame(obs)] * 2, "coverage": 0.0, "steps": 0}
                done = False
            else:
                for action in value:
                    e = envs[index]
                    obs, _, terminated, truncated, info = e["env"].step(action)
                    e["frames"] = [e["frames"][-1], frame(obs)]
                    e["coverage"] = max(e["coverage"], float(info["coverage"]))
                    e["steps"] += 1
                    done = bool(terminated or truncated)
                    if done:
                        break
            e = envs[index]
            stacked = {k: np.stack([f[k] for f in e["frames"]]) for k in e["frames"][0]}
            reply.append((index, stacked, e["coverage"], e["steps"], done))
            if done:
                e["env"].close()
                del envs[index]
        pipe.send(reply)


class Simulator:
    """Набор процессов со средами. Симулятор работает на CPU."""

    def __init__(self, obs_kind, workers=6):
        context = mp.get_context("spawn")
        self.pipes, self.processes = [], []
        for _ in range(workers):
            ours, theirs = context.Pipe()
            process = context.Process(target=_worker, args=(theirs, obs_kind), daemon=True)
            process.start()
            self.pipes.append(ours)
            self.processes.append(process)

    def _call(self, command, values):
        """values: {номер среды: seed или действия}. Среда всегда живет в одном и том же процессе."""
        parts = [[] for _ in self.pipes]
        for index, value in values.items():
            parts[index % len(self.pipes)].append((index, value))
        busy = [(pipe, part) for pipe, part in zip(self.pipes, parts) if part]
        for pipe, part in busy:
            pipe.send((command, part))
        return [row for pipe, _ in busy for row in pipe.recv()]

    def reset(self, seeds):
        return self._call("reset", dict(enumerate(seeds)))

    def step(self, actions):
        return self._call("step", actions)

    def close(self):
        for pipe in self.pipes:
            pipe.send(("close", None))
        for process in self.processes:
            process.join()


def evaluate(policy, simulator, seeds, sampler="ode", steps=10, noise_level=0.7, execute=8, seed=0):
    """Один эпизод на каждый seed среды. seed задает шум политики."""
    import torch

    generator = torch.Generator(policy.device).manual_seed(seed)
    coverage, length = np.zeros(len(seeds)), np.zeros(len(seeds), dtype=int)
    rows = simulator.reset([int(s) for s in seeds])
    while rows:
        rows.sort(key=lambda row: row[0])
        obs = {k: torch.as_tensor(np.stack([row[1][k] for row in rows])).to(policy.device) for k in rows[0][1]}
        if sampler == "ode":
            actions = policy.sample_ode(obs, steps, generator=generator)
        else:
            actions = policy.sample_sde(obs, steps, noise_level, generator=generator)["actions"]
        actions = actions[:, :execute].cpu().numpy().astype(np.float64)
        rows = simulator.step({row[0]: action for row, action in zip(rows, actions)})
        for index, _, cover, count, _ in rows:
            coverage[index], length[index] = cover, count
        rows = [row for row in rows if not row[4]]
    return {"seeds": [int(s) for s in seeds], "max_coverage": coverage.tolist(), "steps": length.tolist()}


def summarize(result):
    """max_overlap - награда среды min(coverage / 0.95, 1). Ее пишут в карточках lerobot."""
    coverage = np.array(result["max_coverage"])
    success = coverage > SUCCESS
    n = len(coverage)
    return {
        "episodes": n,
        "success": round(float(success.mean()), 4),
        "success_se": round(float(np.sqrt(success.mean() * (1 - success.mean()) / n)), 4),
        "max_coverage": round(float(coverage.mean()), 4),
        "max_overlap": round(float(np.minimum(coverage / SUCCESS, 1).mean()), 4),
        "episode_steps": round(float(np.mean(result["steps"])), 1),
    }


def main():
    import torch

    from policy import load_policy

    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("--sampler", choices=["ode", "sde"], default="ode")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--noise-level", type=float, default=0.7)
    parser.add_argument("--execute", type=int, default=8)
    parser.add_argument("--first-seed", type=int, default=100000)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", help="файл json с результатом по эпизодам")
    args = parser.parse_args()

    policy, _ = load_policy(args.weights, args.device)
    simulator = Simulator(policy.config["obs"], args.workers)
    start = time.time()
    seeds = range(args.first_seed, args.first_seed + args.episodes)
    result = evaluate(policy, simulator, seeds, args.sampler, args.steps, args.noise_level, args.execute)
    simulator.close()
    summary = summarize(result) | {"seconds": round(time.time() - start, 1)}
    print(json.dumps(summary))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "summary": summary, **result}, f)


if __name__ == "__main__":
    main()
