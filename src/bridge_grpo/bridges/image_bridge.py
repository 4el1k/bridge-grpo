"""Frozen image bridge: data, pretraining, loading and rollouts.

The drift network predicts the endpoint x1_hat(x, t), so b(x, t) = (x1_hat - x) / (1 - t).
For n < N - 1 the policy chooses a_n ~ N(dt * u_theta(s_n), dt * I) and

    X_{n+1} = X_n + b(X_n, t_n) dt + sigma * a_n.

The last step has no noise and no control: X_N = x1_hat(X_{N-1}, t_{N-1}).
"""

from __future__ import annotations

import copy
import gzip
import math
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from bridge_grpo import distributed
from bridge_grpo.bridges.unet import UNet
from bridge_grpo.io import dump_json
from bridge_grpo.profiling import GpuMonitor, peak_memory_mib, synchronize

MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = {
    True: ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
    False: ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"),
}


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_mnist(data_dir: Path, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Images (n, 1, 32, 32) in [-1, 1] and labels (n,); files are downloaded on first use."""
    data_dir.mkdir(parents=True, exist_ok=True)
    arrays = []
    for name, offset in zip(MNIST_FILES[train], (16, 8)):
        path = data_dir / name
        if not path.exists():
            urllib.request.urlretrieve(MNIST_URL + name, path)
        arrays.append(np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=offset))
    images = torch.tensor(arrays[0].reshape(-1, 1, 28, 28).copy()).float() / 127.5 - 1
    return F.pad(images, (2, 2, 2, 2), value=-1.0), torch.tensor(arrays[1].copy()).long()


def digit_classifier() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
        nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(1024, 10),
    )


def classifier_features(classifier: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Pooled features (n, 64) of the last convolution."""
    return classifier[:6](x).mean((2, 3))


def frechet_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    """Frechet distance between Gaussian fits of two feature samples."""
    a, b = a.double().cpu(), b.double().cpu()
    values, vectors = torch.linalg.eigh(a.T.cov())
    root = (vectors * values.clamp(min=0).sqrt()) @ vectors.T
    cross = torch.linalg.eigvalsh(root @ b.T.cov() @ root).clamp(min=0).sqrt().sum()
    return ((a.mean(0) - b.mean(0)).square().sum() + a.T.cov().trace() + b.T.cov().trace() - 2 * cross).item()


@dataclass
class Rollout:
    x: torch.Tensor  # states (N - 1, B, 1, H, W)
    x1_hat: torch.Tensor  # endpoints predicted by the frozen drift, same shape
    action: torch.Tensor  # a_n, same shape
    log_ratio: torch.Tensor  # log pi_theta / pi_ref of every step (N - 1, B)
    kl: torch.Tensor  # analytic KL of every step (N - 1, B)
    end: torch.Tensor  # X_N (B, 1, H, W)


def log_ratio_and_kl(u: torch.Tensor, action: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    """l_n = u^T a_n - dt/2 ||u||^2 and KL_n = dt/2 ||u||^2, summed over the pixels."""
    kl = 0.5 * dt * u.square().sum((-3, -2, -1))
    return (u * action).sum((-3, -2, -1)) - kl, kl


class ImageBridge:
    def __init__(self, config: dict, net: nn.Module, classifier: nn.Module, device: torch.device) -> None:
        self.net = net.to(device).eval().requires_grad_(False)
        self.classifier = classifier.to(device).eval().requires_grad_(False)
        self.device = device
        self.n_steps = int(config["n_steps"])
        self.sigma = float(config["diffusion_sigma"])
        self.dt = 1.0 / self.n_steps
        self.target_digit = int(config["target_digit"])

    def times(self, n: int, size: int) -> torch.Tensor:
        return torch.full((size,), n * self.dt, device=self.device)

    def endpoint(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """x1_hat(x, t) of the frozen drift."""
        with torch.autocast("cuda", torch.bfloat16, enabled=self.device.type == "cuda"):
            return self.net(x, t).float()

    @torch.no_grad()
    def rollout(self, x: torch.Tensor, controller: nn.Module | None, generator=None, store: bool = True) -> Rollout:
        """Simulate one trajectory per row of ``x``; ``controller=None`` is the base bridge."""
        states, hats, actions, ratios, kls = [], [], [], [], []
        for n in range(self.n_steps - 1):
            t = self.times(n, len(x))
            hat = self.endpoint(x, t)
            noise = torch.randn(x.shape, generator=generator, device=self.device)
            action = math.sqrt(self.dt) * noise
            if controller is not None:
                u = controller(torch.cat([x, hat], 1), t)
                action = action + self.dt * u
                ratio, kl = log_ratio_and_kl(u, action, self.dt)
                ratios.append(ratio)
                kls.append(kl)
            if store:
                states.append(x)
                hats.append(hat)
                actions.append(action)
            x = x + (hat - x) * self.dt / (1 - n * self.dt) + self.sigma * action
        end = self.endpoint(x, self.times(self.n_steps - 1, len(x)))
        zeros = torch.zeros(self.n_steps - 1, len(x), device=self.device)
        stack = lambda items: torch.stack(items) if items else torch.empty(0)  # noqa: E731
        return Rollout(
            stack(states), stack(hats), stack(actions),
            torch.stack(ratios) if ratios else zeros, torch.stack(kls) if kls else zeros, end,
        )


@torch.no_grad()
def bridge_quality(bridge: ImageBridge, starts: torch.Tensor, real: torch.Tensor, seed: int) -> dict:
    """Share of target digits, mean ink and feature distance to real target digits."""
    generator = torch.Generator(bridge.device).manual_seed(seed)
    end = bridge.rollout(starts, None, generator, store=False).end
    features = [classifier_features(bridge.classifier, x) for x in (end, real)]
    return {
        "is_target": (bridge.classifier(end).argmax(1) == bridge.target_digit).float().mean().item(),
        "mean_ink": ((end.clamp(-1, 1) + 1) / 2).mean().item(),
        "real_ink": ((real + 1) / 2).mean().item(),
        "frechet": frechet_distance(*features),
    }


def pretrain(config: dict, repo_root: Path, device_name: str = "auto") -> Path:
    """Train the endpoint predictor and the digit classifier; write the checkpoint and its trace."""
    path = repo_root / config["checkpoint"]["path"]
    if path.exists():
        raise FileExistsError(f"checkpoint already exists: {path}")
    rank, world = distributed.setup()
    device, params = pick_device(device_name), config["pretrain"]
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    if rank == 0:
        load_mnist(repo_root / config["data_dir"], True), load_mnist(repo_root / config["data_dir"], False)
    distributed.mean(0.0, device)
    torch.manual_seed(params["seed"])
    images, labels = (x.to(device) for x in load_mnist(repo_root / config["data_dir"], train=True))
    source, target = images[labels == config["source_digit"]], images[labels == config["target_digit"]]
    test, test_labels = (x.to(device) for x in load_mnist(repo_root / config["data_dir"], train=False))
    n_steps, sigma = config["n_steps"], config["diffusion_sigma"]

    classifier = digit_classifier().to(device)
    net = UNet(1, 1, config["drift"]["channels"], config["drift"]["multipliers"]).to(device)
    torch.manual_seed(params["seed"] + 1 + rank)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)
    for _ in range(params["classifier_iterations"]):
        rows = torch.randint(len(images), (256,), device=device)
        loss = F.cross_entropy(classifier(images[rows]), labels[rows])
        optimizer.zero_grad()
        loss.backward()
        distributed.average_gradients(classifier)
        optimizer.step()
    with torch.no_grad():
        accuracy = (classifier(test).argmax(1) == test_labels).float().mean().item()

    ema = copy.deepcopy(net).requires_grad_(False)
    optimizer = torch.optim.Adam(net.parameters(), lr=params["lr"])
    starts, real = test[test_labels == config["source_digit"]], test[test_labels == config["target_digit"]]
    batch, trace, busy = params["batch_size"] // world, [], 0.0
    with GpuMonitor(enabled=rank == 0) as monitor:
        clock = synchronize(device)
        for step in range(1, params["iterations"] + 1):
            x0 = source[torch.randint(len(source), (batch,), device=device)]
            x1 = target[torch.randint(len(target), (batch,), device=device)]
            t = torch.randint(n_steps, (batch,), device=device) / n_steps
            s = t[:, None, None, None]
            x = (1 - s) * x0 + s * x1 + sigma * (s * (1 - s)).sqrt() * torch.randn_like(x0)
            with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
                prediction = net(x, t)
            loss = (prediction.float() - x1).square().mean()
            optimizer.zero_grad()
            loss.backward()
            distributed.average_gradients(net)
            optimizer.step()
            decay = min(params["ema"], step / (step + 10))
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - decay)
            if step % params["validate_every"] == 0 or step == params["iterations"]:
                busy += synchronize(device) - clock
                row = {"iteration": step, "seconds": busy, "loss": distributed.mean(loss.item(), device)}
                row |= {"images_per_second": step * batch * world / busy}
                if rank == 0:
                    row |= bridge_quality(ImageBridge(config, copy.deepcopy(ema), classifier, device), starts, real, 7)
                    classifier.requires_grad_(False)
                    trace.append(row)
                    print("pretrain " + " ".join(f"{k} {v:.4g}" for k, v in row.items()), flush=True)
                distributed.mean(0.0, device)
                clock = synchronize(device)
    memory = peak_memory_mib(device)
    if rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"net": ema.state_dict(), "classifier": classifier.state_dict(), "config": config}, path)
        summary = {
            "parameters": sum(p.numel() for p in net.parameters()), "classifier_test_accuracy": accuracy, "world_size": world,
            "train_seconds": busy, "peak_memory_mib": memory, "gpu": monitor.summary(), "trace": trace,
        }
        dump_json(path.with_suffix(".json"), summary)
    distributed.mean(0.0, device)
    return path


def load(config: dict, repo_root: Path, device: torch.device) -> ImageBridge:
    """Read the frozen bridge; the checkpoint must match the bridge config."""
    state = torch.load(repo_root / config["checkpoint"]["path"], map_location="cpu", weights_only=True)
    for key in ("source_digit", "target_digit", "diffusion_sigma", "n_steps", "drift"):
        if state["config"][key] != config[key]:
            raise ValueError(f"checkpoint was trained with another '{key}': {state['config'][key]} != {config[key]}")
    net = UNet(1, 1, config["drift"]["channels"], config["drift"]["multipliers"])
    net.load_state_dict(state["net"])
    classifier = digit_classifier()
    classifier.load_state_dict(state["classifier"])
    return ImageBridge(config, net, classifier, device)
