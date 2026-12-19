"""Training and evaluation loop of one run.

Image bridges (``bridge.kind: image_bridge_matching``) run in ``bridge_grpo.image_trainer``.

The 2-D loop is not ported yet. Outline, following sections 3 and 5 of the preprint; the code lives in
``notebooks/Bridge_GRPO_AM_comparison.ipynb``:

1. Seed everything and set ``torch.set_num_threads(train.torch_threads)``.
2. Load the frozen bridge (``bridges.dsbm.load``) and build the zero-initialised controller
   (``bridges.nets.Controller``); AM and GRPO start from the same initial weights.
3. For ``train.iterations`` iterations: sample ``n_starts`` starts, roll out ``group_size``
   trajectories per start from the stored Gaussian noises (common random numbers), compute
   the method loss and take ``updates_per_batch`` Adam steps.
4. Evaluate on ``eval.n_test_starts`` common test starts with aligned noises: ``J``, its
   standard error, KL, reward, ``eta`` and ``TV_quad`` against the SNIS reference.
5. Write ``config.json`` (manifest), ``trace.json``, ``metrics.json`` and
   ``experiment_result.md`` into the run directory.

Methods with ``trained: false`` (``doob_euler``) skip step 3 and are only evaluated.
"""

from __future__ import annotations

from pathlib import Path

from bridge_grpo.config import RunSpec

_GUIDANCE = (
    "the training loop is not ported yet: move the code of "
    "notebooks/Bridge_GRPO_AM_comparison.ipynb into bridge_grpo.trainer.run"
)


def run(run: RunSpec, repo_root: Path, command: str) -> Path:
    """Train and evaluate ``run``; return its results directory."""
    if run.bridge["kind"] == "image_bridge_matching":
        from bridge_grpo import image_trainer

        return image_trainer.run(run, repo_root, command)
    raise NotImplementedError(_GUIDANCE)
