# Code Experiment Plan

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: plan
- Origin Date: 2026-12-19
- Verification Status: UNVERIFIED
- Version Label: code_plan_v1
- Upstream Dependencies: Bridge_GRPO_preprint.md v0.1 (2026-12-19)

## Experiment Overview

- **Title**: Зависящий от состояния бейслайн V* = β log h для policy gradient
- **Objective**: Первоочередное действие 5 (раздел 9, опционально): исследовать дисперсию policy
  gradient с бейслайном V*(x, t) = β log h(x, t), вычисленным заранее по сеточному эталону.
- **Hypothesis**: Черновик: вычитание не зависящего от действия бейслайна не смещает on-policy
  оценку градиента, но дисперсию уменьшает не гарантированно — V* есть оптимальная стоимость, а
  не функция стоимости текущей политики (раздел 9).
- **Type**: training
- **Status**: planned

## Setup

- **Language/Framework**: Python 3.10+, PyTorch; CPU, один поток
- **Entry Command**: `uv run python -m bridge_grpo run --experiment 07_state_baseline_vstar`
- **Working Directory**: корень репозитория
- **Dependencies**: `pyproject.toml`
- **Environment**: CPU; 2 запуска обучения; стоимость предвычисления h учитывается отдельно

## Inputs

| Input | Path | Description |
|-------|------|-------------|
| Матрица эксперимента | `configs/experiment/07_state_baseline_vstar.yaml` | Bridge-GRPO с `state_baseline: none` и `v_star` |
| Награда | `configs/reward/step_quadrant.yaml` | черновик: награда раздела 7.3 |
| Эталон | `configs/reference/pde_tilt.yaml` | h на сетке — источник V* |

## Expected Outputs

| Output | Path | Format | Success Criterion |
|--------|------|--------|------------------|
| Метрики запуска | `experiments/07_state_baseline_vstar/results/<run_id>/metrics.json` | JSON | есть `J`, `eta` |
| Диагностика оценки | `experiments/07_state_baseline_vstar/results/<run_id>/estimator.json` | JSON | дисперсия градиента по шагам времени |
| Стоимость предвычисления | `experiments/07_state_baseline_vstar/results/reference/` | JSON | время расчёта h |

## Monitoring Configuration

- **Timeout**: 1 h
- **Monitor files**: `experiments/07_state_baseline_vstar/results/*/metrics.json`
- **Experiment type override**: training
- **Metric file**: `experiments/07_state_baseline_vstar/results/<run_id>/trace.json`
- **Metric key**: `J`

## Analysis Plan

- **Primary metric**: дисперсия оценки градиента; вторичная — η
- **Success threshold**: не задан
- **Comparison**: Bridge-GRPO с LOO-бейслайном (η = 76,88 %); численный контроль — прямое
  управление через h (Doob Euler) остаётся в сравнении обязательно.

## Decisions Pending

- Награда: ступенчатая (в матрице) или обе.
- Способ интерполяции V* между узлами сетки и его вклад в смещение оценки.
