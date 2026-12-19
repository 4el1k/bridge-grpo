# Code Experiment Plan

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: plan
- Origin Date: 2026-12-19
- Verification Status: UNVERIFIED
- Version Label: code_plan_v1
- Upstream Dependencies: Bridge_GRPO_preprint.md v0.1 (2026-12-19)

## Experiment Overview

- **Title**: Adjoint Matching на гладком приближении ступенчатой награды
- **Objective**: Первоочередное действие 4 (раздел 9): дополнить сравнение AM на гладком
  приближении `R_k(x) = sigmoid(k·x2) − sigmoid(−k·x1)` при разных k. Все методы оцениваются по
  исходной ступенчатой награде.
- **Hypothesis**: Черновик: при больших k градиент суррогата мал вдали от осей, и AM с нулевой
  инициализацией почти не меняет управление; при малых k суррогат искажает цель, и J на исходной
  награде ниже, чем у Bridge-GRPO.
- **Type**: training
- **Status**: planned

## Setup

- **Language/Framework**: Python 3.10+, PyTorch; CPU, один поток
- **Entry Command**: `uv run python -m bridge_grpo run --experiment 06_am_sigmoid_surrogate`
- **Working Directory**: корень репозитория
- **Dependencies**: `pyproject.toml`
- **Environment**: CPU; 7 запусков обучения и оценки

## Inputs

| Input | Path | Description |
|-------|------|-------------|
| Матрица эксперимента | `configs/experiment/06_am_sigmoid_surrogate.yaml` | AM при k ∈ {1, 2, 5, 10, 20}; сравнение с Bridge-GRPO и Doob Euler |
| Награда оценивания | `configs/reward/step_quadrant.yaml` | исходная ступенька — для всех методов |
| Награда обучения | `configs/reward/sigmoid_surrogate.yaml` с overrides `k` | только для AM |

## Expected Outputs

| Output | Path | Format | Success Criterion |
|--------|------|--------|------------------|
| Метрики запуска | `experiments/06_am_sigmoid_surrogate/results/<run_id>/metrics.json` | JSON | `J`, `eta`, `tv_quad` на `step_quadrant` |
| Сводка | `experiments/06_am_sigmoid_surrogate/summary.md` | Markdown | J и η против k; norms градиента суррогата на траекториях |

## Monitoring Configuration

- **Timeout**: 2 h
- **Monitor files**: `experiments/06_am_sigmoid_surrogate/results/*/metrics.json`
- **Experiment type override**: training
- **Metric file**: `experiments/06_am_sigmoid_surrogate/results/<run_id>/trace.json`
- **Metric key**: `J`

## Analysis Plan

- **Primary metric**: J и η на исходной ступенчатой награде
- **Success threshold**: не задан
- **Comparison**: Bridge-GRPO (η = 76,88 %) и Doob Euler (η = 88,88 %) из раздела 7

## Decisions Pending

- Сетка k: в препринте «при разных k»; в матрице {1, 2, 5, 10, 20}.
- Порог k, при котором суррогат считается «крутым», и критерий затухания или взрыва градиента.
