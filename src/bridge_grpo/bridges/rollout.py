"""Euler–Maruyama rollouts of the controlled bridge and the quantities GRPO needs (section 3.1).

With dt = 1/N and sigma = 1 the policy chooses a_n ~ N(dt * u_theta(s_n), dt * I) and the
environment is deterministic given the state and the action:

    X_{n+1} = X_n + b(X_n, t_n) dt + a_n,        a_n = u(X_n, t_n) dt + sqrt(dt) eps_n
    l_n     = log pi_theta(a_n | s_n) - log pi_ref(a_n | s_n) = u^T a_n - dt/2 ||u||^2
    KL_n    = dt/2 ||u_theta(X_n, t_n)||^2
    J_N     = E[ R(X_N) - beta * sum_n KL_n ]

    rollout(drift, controller, x0, eps, n_steps) -> (path, u, a)
        x0 (B, 2), eps (B, G, N, 2) -> path (B, G, N+1, 2), u and a (B, G, N, 2)
    transition_log_ratio(u, a, dt)    l_n for sigma = 1
    step_kl(u, dt)                    analytic KL of one transition
    suffix_costs(costs)               sum of the costs from each step to the end

Storing ``eps`` and restoring the generator state gives the common random numbers of the
paired AM / GRPO comparison (preprint 5.3).

Port from: notebooks/Bridge_GRPO_AM_comparison.ipynb.
"""

from __future__ import annotations

SOURCE = "notebooks/Bridge_GRPO_AM_comparison.ipynb"


def rollout(drift, controller, x0, eps, n_steps: int):  # pragma: no cover - stub
    raise NotImplementedError(f"port from {SOURCE}")


def transition_log_ratio(u, a, dt: float):  # pragma: no cover - stub
    raise NotImplementedError(f"port from {SOURCE}")


def step_kl(u, dt: float):  # pragma: no cover - stub
    raise NotImplementedError(f"port from {SOURCE}")


def suffix_costs(costs):  # pragma: no cover - stub
    raise NotImplementedError(f"port from {SOURCE}")
