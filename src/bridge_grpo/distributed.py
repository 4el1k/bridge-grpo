"""Several GPUs with ``torchrun``: every rank samples its own data, gradients are averaged.

    torchrun --nproc_per_node=2 -m bridge_grpo run --experiment 08_mnist_2to3_step

Without ``torchrun`` every function works for one process.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist


def setup() -> tuple[int, int]:
    """Join the process group if ``torchrun`` started it; return (rank, world size)."""
    if "RANK" in os.environ and not dist.is_initialized():
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def average_gradients(module: torch.nn.Module) -> None:
    if not dist.is_initialized():
        return
    flat = torch.cat([p.grad.flatten() for p in module.parameters()])
    dist.all_reduce(flat)
    flat /= dist.get_world_size()
    offset = 0
    for p in module.parameters():
        p.grad.copy_(flat[offset : offset + p.numel()].view_as(p))
        offset += p.numel()


def broadcast(module: torch.nn.Module) -> None:
    """Copy the weights of rank 0 to every rank."""
    if dist.is_initialized():
        for p in module.parameters():
            dist.broadcast(p.data, 0)


def gather(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Concatenate equally shaped tensors of all ranks along ``dim``."""
    if not dist.is_initialized():
        return x
    parts = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, x.contiguous())
    return torch.cat(parts, dim)


def mean(value: float, device: torch.device) -> float:
    """Average a scalar over the ranks."""
    return gather(torch.tensor([value], device=device, dtype=torch.float32), 0).mean().item()
