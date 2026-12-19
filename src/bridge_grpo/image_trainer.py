"""Training and evaluation of one run on an image bridge.

For a binary reward the largest J over all path measures is known up to
p(x0) = P(R = 1 | x0) under the base bridge, whatever the dimension of the state:

    J*(x0) = beta * log(1 + p(x0) * (exp(1 / beta) - 1))

J* is an upper bound: Gaussian steps with a fixed covariance and a finite N do not reach it,
so eta = 1 is not attainable. p(x0) is estimated with ``eval.reference_rollouts`` base
rollouts per test start and cached next to the checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import torch

from bridge_grpo import distributed, report
from bridge_grpo.bridges import image_bridge
from bridge_grpo.bridges.unet import UNet
from bridge_grpo.config import RunSpec
from bridge_grpo.io import dump_json, file_sizes, prepare_run_dir, write_manifest
from bridge_grpo.metrics import gap_closed
from bridge_grpo.profiling import GpuMonitor, peak_memory_mib, synchronize
from bridge_grpo.registry import load

CHUNK = 4096  # trajectories per simulation pass
STATES = 8192  # states per backward pass


def optimal_value(p: torch.Tensor, beta: float) -> torch.Tensor:
    """J*(x0) for a reward in {0, 1} with base success probability ``p``."""
    return beta * torch.log1p(p * math.expm1(1 / beta))


def optimal_success(p: torch.Tensor, beta: float) -> torch.Tensor:
    """Success probability of the exact conditional tilt."""
    return p * math.exp(1 / beta) / (1 + p * math.expm1(1 / beta))


def build_controller(config: dict, device: torch.device) -> UNet:
    return UNet(2, 1, config["channels"], config["multipliers"], zero_output=True).to(device)


def train(run: RunSpec, bridge, controller, reward, method, starts: torch.Tensor, validate=None) -> tuple[list, list]:
    """Optimise ``controller`` in place; return the training and the validation curves.

    ``seconds`` counts sampling and updates only, not validation.
    """
    params, trace, checks, busy = run.train, [], [], 0.0
    rank, world = distributed.setup()
    device, group, n_starts = bridge.device, params["group_size"], params["n_starts"] // world
    optimizer = torch.optim.Adam(controller.parameters(), lr=params["optimizer"]["lr"])
    noise = torch.Generator(device).manual_seed(1000 * run.seed + rank)
    choice = torch.Generator().manual_seed(1000 * run.seed + rank)
    every = run.eval["validation"]["every_iterations"]
    if validate:
        checks.append({"iteration": 0, "seconds": 0.0, "trajectories": 0} | validate())
    for iteration in range(1, params["iterations"] + 1):
        clock = synchronize(device)
        x0 = starts[torch.randint(len(starts), (n_starts,), generator=choice)].repeat_interleave(group, 0).to(device)
        batch = bridge.rollout(x0, controller, noise)
        r = reward.value(batch.end)
        advantage = method.advantages(r, batch.log_ratio, group)
        sampled, steps = synchronize(device), len(batch.x)
        for _ in range(params["updates_per_batch"]):
            optimizer.zero_grad()
            for part in torch.arange(steps).split(max(1, STATES // len(x0))):
                x, hat = batch.x[part].flatten(0, 1), batch.x1_hat[part].flatten(0, 1)
                t = (part.to(device) * bridge.dt).repeat_interleave(len(x0))
                u = controller(torch.cat([x, hat], 1), t)
                new, _ = image_bridge.log_ratio_and_kl(u, batch.action[part].flatten(0, 1), bridge.dt)
                loss = method.loss((new, batch.log_ratio[part].flatten(), advantage[part].flatten()))
                (loss * len(part) / steps).backward()
            distributed.average_gradients(controller)
            norm = torch.nn.utils.clip_grad_norm_(controller.parameters(), params["grad_norm_clip"], error_if_nonfinite=True)
            optimizer.step()
        finished = synchronize(device)
        busy += finished - clock
        success, kl = distributed.mean(r.mean().item(), device), distributed.mean(batch.kl.sum(0).mean().item(), device)
        flat = distributed.mean((r.view(-1, group).std(1) == 0).float().mean().item(), device)
        trace.append({
            "iteration": iteration, "seconds": busy, "sampling_seconds": sampled - clock, "update_seconds": finished - sampled,
            "success": success, "kl": kl, "J": success - run.beta * kl, "flat_groups": flat, "grad_norm": norm.item(),
        })  # fmt: skip
        if validate and (iteration % every == 0 or iteration == params["iterations"]):
            row = {"iteration": iteration, "seconds": busy, "trajectories": iteration * n_starts * world * group}
            checks.append(row | validate())
            if rank == 0:
                print("  " + " ".join(f"{k} {v:.4g}" for k, v in checks[-1].items()), flush=True)
    return trace, checks


@torch.no_grad()
def simulate(bridge, controller, reward, starts, repeats: int, seed: int, keep: bool = False) -> dict:
    """Roll out ``repeats`` trajectories per start, shared between the GPUs; results are (starts, repeats)."""
    rank, world = distributed.setup()
    share = max(1, repeats // world)
    generator = torch.Generator(bridge.device).manual_seed(1000 * seed + rank)
    rows = {key: [] for key in ("reward", "kl", "is_target", "distance", "border", "features")}
    margin = torch.ones(starts.shape[-2:], dtype=torch.bool, device=bridge.device)
    margin[3:-3, 3:-3] = False
    first = []
    for x0 in starts.to(bridge.device).repeat_interleave(share, 0).split(CHUNK):
        out = bridge.rollout(x0, controller, generator, store=False)
        rows["reward"].append(reward.value(out.end))
        rows["kl"].append(out.kl.sum(0))
        rows["is_target"].append((bridge.classifier(out.end).argmax(1) == bridge.target_digit).float())
        rows["border"].append(((out.end.clamp(-1, 1) + 1) / 2)[:, 0, margin].mean(1))
        rows["distance"].append((out.end - x0).square().mean((1, 2, 3)).sqrt())
        rows["features"].append(image_bridge.classifier_features(bridge.classifier, out.end))
        first.append(out.end.cpu() if keep else None)
    result = {key: torch.cat(values).unflatten(0, (len(starts), share)) for key, values in rows.items()}
    result = {key: distributed.gather(value, 1).cpu() for key, value in result.items()}
    if keep:
        result["images"] = torch.cat(first).unflatten(0, (len(starts), share))[:, 0]
    return result


def summarize(sample: dict, beta: float) -> dict:
    J = (sample["reward"] - beta * sample["kl"]).mean(1)
    return {
        "success": sample["reward"].mean().item(),
        "kl": sample["kl"].mean().item(),
        "J": J.mean().item(),
        "se_J": (J.std() / math.sqrt(len(J))).item(),
        "is_target": sample["is_target"].mean().item(),
        "success_and_target": (sample["reward"] * sample["is_target"]).mean().item(),
        "border_ink": sample["border"].mean().item(),
        "distance": sample["distance"].mean().item(),
    }


def reference(run: RunSpec, bridge, reward, starts: torch.Tensor, repo_root: Path) -> dict:
    """p(x0) of the base bridge and features of samples from the exact tilt; cached on disk."""
    ev = run.eval
    key = json.dumps([run.bridge, run.reward, run.beta, ev["seed"], len(starts), ev["reference_rollouts"]], sort_keys=True)
    path = (repo_root / run.bridge["checkpoint"]["path"]).with_suffix(f".ref-{hashlib.sha256(key.encode()).hexdigest()[:12]}.pt")
    if path.exists():
        return torch.load(path, weights_only=True)
    sample = simulate(bridge, None, reward, starts, ev["reference_rollouts"], ev["seed"])
    weights = (sample["reward"] / run.beta).exp()
    picked = torch.multinomial(weights, 2 * ev["rollouts_per_start"], replacement=True, generator=torch.Generator().manual_seed(ev["seed"]))
    tilt = sample["features"].gather(1, picked[..., None].expand(-1, -1, sample["features"].shape[-1]))
    result = {"p": sample["reward"].mean(1), "tilt_features": tilt.clone()}
    if distributed.setup()[0] == 0:
        torch.save(result, path)
    return result


def eta_interval(J: torch.Tensor, p: torch.Tensor, J_star: torch.Tensor, draws: int = 2000) -> list[float]:
    """95% bootstrap interval of eta over the test starts; it does not cover the training seed."""
    rows = torch.randint(len(J), (draws, len(J)), generator=torch.Generator().manual_seed(0))
    eta = (J - p)[rows].mean(1) / (J_star - p)[rows].mean(1)
    return torch.quantile(eta, torch.tensor([0.025, 0.975])).tolist()


def save_figures(run_dir: Path, rows: dict[str, torch.Tensor], checks: list[dict], metrics: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(rows), 1, figsize=(12, 0.95 * len(rows)))
    for axis, (name, images) in zip(axes, rows.items()):
        axis.imshow(torch.cat(list(images[:, 0]), 1).clamp(-1, 1), cmap="gray", vmin=-1, vmax=1)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_ylabel(name, rotation=0, ha="right", va="center")
    fig.tight_layout()
    fig.savefig(run_dir / "samples.png", dpi=150)
    plt.close(fig)

    levels = {"success": metrics["tilt_success"], "J": metrics["J_star"], "kl": metrics["tilt_kl"]}
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.2))
    for axis, key in zip(axes, ("success", "J", "kl", "is_target")):
        axis.plot([row["seconds"] for row in checks], [row[key] for row in checks], marker=".")
        if key in levels:
            axis.axhline(levels[key], ls="--", c="black", label="exact tilt")
            axis.legend()
        axis.set(title=key, xlabel="training seconds")
    fig.tight_layout()
    fig.savefig(run_dir / "training.png", dpi=150)
    plt.close(fig)


def run(run: RunSpec, repo_root: Path, command: str) -> Path:
    """Train and evaluate ``run``; return its results directory."""
    rank, world = distributed.setup()
    device = image_bridge.pick_device(run.train["device"])
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    bridge = image_bridge.load(run.bridge, repo_root, device)
    run_dir = run.results_dir(repo_root)
    if rank == 0:
        prepare_run_dir(run_dir.parent, run.run_id)
        write_manifest(run_dir, run, command, repo_root)
    started = time.perf_counter()
    torch.manual_seed(run.seed)
    reward = load("reward", run.reward["name"])(run.reward)
    train_reward = load("reward", run.train_reward["name"])(run.train_reward)
    method = load("method", run.method["name"])(run.method, run.beta)
    controller = build_controller(run.controller, device)
    data_dir, digit, ev = repo_root / run.bridge["data_dir"], run.bridge["source_digit"], run.eval
    images, labels = image_bridge.load_mnist(data_dir, train=False)
    starts = images[labels == digit][: ev["n_test_starts"]]
    real = image_bridge.classifier_features(bridge.classifier, images[labels == run.bridge["target_digit"]].to(device))

    exact = reference(run, bridge, reward, starts, repo_root)
    p = exact["p"]
    J_base, J_star = p.mean().item(), optimal_value(p, run.beta).mean().item()

    def validate() -> dict:
        row = summarize(
            simulate(bridge, controller, reward, starts, ev["validation"]["n_rollouts_per_start"], ev["seed"] + 2), run.beta
        )
        return row | {"eta": gap_closed(row["J"], J_base, J_star)}

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    images, labels = image_bridge.load_mnist(data_dir, train=True)
    with GpuMonitor(enabled=rank == 0) as monitor:
        trace, checks = train(run, bridge, controller, train_reward, method, images[labels == digit], validate)
    memory = peak_memory_mib(device)

    base = simulate(bridge, None, reward, starts, ev["rollouts_per_start"], ev["seed"] + 1, keep=True)
    tuned = simulate(bridge, controller, reward, starts, ev["rollouts_per_start"], ev["seed"] + 1, keep=True)
    if rank:
        return run_dir
    metrics = summarize(tuned, run.beta)
    q, train_seconds = optimal_success(p, run.beta), trace[-1]["seconds"]
    trajectories = len(trace) * run.train["n_starts"] * run.train["group_size"]
    half = ev["rollouts_per_start"]
    tilt, other = exact["tilt_features"][:, :half].flatten(0, 1), exact["tilt_features"][:, half:].flatten(0, 1)
    for sample, target in ((tuned, metrics), (base, metrics.setdefault("base", summarize(base, run.beta)))):
        target["frechet_to_tilt"] = image_bridge.frechet_distance(sample["features"].flatten(0, 1), tilt)
        target["frechet_to_real"] = image_bridge.frechet_distance(sample["features"].flatten(0, 1), real)
    metrics["frechet_floor"] = image_bridge.frechet_distance(other, tilt)
    metrics |= {
        "eta": gap_closed(metrics["J"], J_base, J_star),
        "eta_interval": dict(zip(("low", "high"), eta_interval(
            (tuned["reward"] - run.beta * tuned["kl"]).mean(1), p, optimal_value(p, run.beta)
        ))),
        "J_base": J_base,
        "J_star": J_star,
        "tilt_success": q.mean().item(),
        "tilt_kl": ((q.mean().item() - J_star) / run.beta),
        "starts_without_success": (p == 0).float().mean().item(),
        "drift_parameters": sum(v.numel() for v in bridge.net.parameters()),
        "controller_parameters": sum(v.numel() for v in controller.parameters()),
        "train_seconds": train_seconds,
    }
    profile = {
        "world_size": world,
        "trajectories": trajectories,
        "trajectories_per_second": trajectories / train_seconds,
        "transitions_per_second": trajectories * (bridge.n_steps - 1) / train_seconds,
        "sampling_share": sum(row["sampling_seconds"] for row in trace) / train_seconds,
        "peak_memory_mib": memory,
        "whole_cards": monitor.summary(),
    }
    dump_json(run_dir / "trace.json", trace)
    dump_json(run_dir / "validation.json", checks)
    dump_json(run_dir / "gpu.json", monitor.samples)
    dump_json(run_dir / "metrics.json", metrics)
    dump_json(run_dir / "profile.json", profile)
    torch.save({"controller": controller.state_dict(), "config": run.resolved()}, run_dir / "controller.pt")
    columns = ev["grid_columns"]
    save_figures(
        run_dir,
        {"source": starts[:columns], "base": base["images"][:columns], "GRPO": tuned["images"][:columns]},
        checks,
        metrics,
    )
    text = report.experiment_result_md(
        run_id=run.run_id,
        command=command,
        working_directory=str(repo_root),
        status="completed",
        duration=time.perf_counter() - started,
        exit_code=0,
        output_files=file_sizes(run_dir),
        summary=f"success {J_base:.3f} -> {metrics['success']:.3f} (exact tilt {metrics['tilt_success']:.3f}), "
        f"KL {metrics['kl']:.3f}, J {metrics['J']:.4f}, J* {J_star:.4f}, eta {metrics['eta']:.4f}",
        experiment=run.experiment,
    )
    (run_dir / "experiment_result.md").write_text(text, encoding="utf-8")
    return run_dir
