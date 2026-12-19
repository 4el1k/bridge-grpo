"""Bridge-GRPO: KL-regularized fine-tuning of a pretrained diffusion bridge.

The package implements the conditional exponential tilt of a frozen bridge under a terminal
reward (``Bridge_GRPO_preprint.md``, sections 2-5): a residual controller is trained so that
``J(theta) = E[R(X_1)] - beta * KL(Q_theta || P)`` is maximised, and the result is compared
with the numerical reference of the optimal control.

Layout::

    config      config groups, experiment matrices, RunSpec
    cli         python -m bridge_grpo {plan, run, validate, reference, pretrain}
    trainer     training and evaluation loop of one run
    metrics     J, KL, gap closed, TV over quadrants, ...
    repro       reproducibility comparison (ARS experiment-agent protocol)
    report      Material Passport, Experiment Result, Validation Report (ARS formats)
    io          run directories, manifest, environment capture

``bridges/``, ``rewards/``, ``reference/`` and ``methods/`` are API stubs: signatures and
formulas are fixed here, the bodies are ported from ``notebooks/`` (see each module).
"""

__version__ = "0.1.0"
