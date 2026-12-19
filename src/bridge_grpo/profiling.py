"""GPU load, memory and power during a run."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time

import torch

from bridge_grpo import distributed

QUERY = "index,utilization.gpu,memory.used,power.draw"


class GpuMonitor:
    """Samples ``nvidia-smi`` in a background thread; does nothing without NVIDIA tools.

    Load, memory and power describe whole cards, including other processes on them.
    """

    def __init__(self, interval: float = 1.0, enabled: bool = True) -> None:
        self.interval, self.samples = interval, []
        self.enabled = enabled and shutil.which("nvidia-smi") is not None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        started = time.perf_counter()
        while not self._stop.wait(self.interval):
            out = subprocess.run(
                ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"], capture_output=True, text=True
            ).stdout
            for line in out.strip().splitlines():
                try:
                    index, load, memory, power = (float(v) for v in line.split(","))
                except ValueError:
                    continue
                self.samples.append(
                    {"seconds": time.perf_counter() - started, "gpu": int(index), "load": load, "memory_mib": memory, "power_w": power}
                )

    def __enter__(self) -> "GpuMonitor":
        if self.enabled:
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        if self.enabled:
            self._stop.set()
            self._thread.join()

    def summary(self) -> dict:
        result = {}
        for gpu in sorted({s["gpu"] for s in self.samples}):
            rows = [s for s in self.samples if s["gpu"] == gpu]
            result[f"gpu{gpu}"] = {
                "samples": len(rows),
                "mean_load_percent": sum(s["load"] for s in rows) / len(rows),
                "max_memory_mib": max(s["memory_mib"] for s in rows),
                "mean_power_w": sum(s["power_w"] for s in rows) / len(rows),
            }
        return result


def synchronize(device: torch.device) -> float:
    """Wait for the device and return the clock."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def peak_memory_mib(device: torch.device) -> dict:
    """Largest allocated and reserved memory over the ranks since the last reset."""
    if device.type != "cuda":
        return {}
    values = torch.tensor(
        [[torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)]], device=device, dtype=torch.float32
    )
    allocated, reserved = (distributed.gather(values, 0).max(0).values / 2**20).tolist()
    return {"allocated": allocated, "reserved": reserved}
