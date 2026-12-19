# Code Experiment Plan

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: plan
- Origin Date: 2026-12-19
- Verification Status: UNVERIFIED
- Version Label: code_plan_v1
- Upstream Dependencies: Bridge_GRPO_preprint.md v0.1 (2026-12-19)

## Experiment Overview

- **Title**: Число шагов Эйлера и сетка численного эталона
- **Objective**: Первоочередное действие 2 (раздел 9): проверить N ∈ {20, 40, 80, 160} и
  несколько размеров пространственной сетки при одинаковых параметрах моста; разделить ошибку
  обучения, ошибку сеточного эталона и ограничение дискретной политики.
- **Hypothesis**: Черновик, в препринте не сформулирована: доля η, не закрытая Bridge-GRPO,
  меняется с N; часть зазора при N = 40 относится к ошибке эталона, а не к обучению.
- **Type**: training
- **Status**: planned

## Setup

- **Language/Framework**: Python 3.10+, PyTorch, NumPy; CPU, один поток
- **Entry Command**: `uv run python -m bridge_grpo run --experiment 04_discretization_and_grid`
- **Working Directory**: корень репозитория
- **Dependencies**: `pyproject.toml`
- **Environment**: CPU; 8 запусков обучения, число переходов растёт с N при том же числе траекторий

## Inputs

| Input | Path | Description |
|-------|------|-------------|
| Матрица эксперимента | `configs/experiment/04_discretization_and_grid.yaml` | Bridge-GRPO и Doob Euler при N ∈ {20, 40, 80, 160} |
| Награда | `configs/reward/step_quadrant.yaml` | черновик: награда раздела 7.3, где порог η не достигнут |
| Эталон | `configs/reference/chain_tilt.yaml`, `configs/reference/pde_tilt.yaml` | J_N* для каждого N и каждой сетки |

## Expected Outputs

| Output | Path | Format | Success Criterion |
|--------|------|--------|------------------|
| Метрики запуска | `experiments/04_discretization_and_grid/results/<run_id>/metrics.json` | JSON | есть `J`, `eta` |
| Эталон по N и сетке | `experiments/04_discretization_and_grid/results/reference/` | JSON | `J_star`, `mass_error` для каждой пары (N, сетка) |
| Сводка | `experiments/04_discretization_and_grid/summary.md` | Markdown | J и η против N; J_N* против размера сетки |

## Monitoring Configuration

- **Timeout**: 3 h
- **Monitor files**: `experiments/04_discretization_and_grid/results/*/metrics.json`
- **Experiment type override**: training
- **Metric file**: `experiments/04_discretization_and_grid/results/<run_id>/trace.json`
- **Metric key**: `J`

## Analysis Plan

- **Primary metric**: η(J) как функция N; J_N*(N, сетка)
- **Success threshold**: не задан
- **Comparison**: Doob Euler как достижимый ориентир в классе политик; N = 40 — точка препринта
  (η = 76,88 % у Bridge-GRPO, 88,88 % у Doob Euler)

## Decisions Pending

- Как правка `bridge.n_steps` в конфиге соотносится с числом шагов, записанным в `base.pt`.
- Набор размеров сетки; число подшагов PDE на переход при N ≠ 40 (4 подшага дают 160 только при N = 40).
- Бюджет: равное число траекторий (в матрице) или равное число переходов.
