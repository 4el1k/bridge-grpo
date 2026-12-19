# Code Experiment Plan

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: plan
- Origin Date: 2026-12-19
- Verification Status: UNVERIFIED
- Version Label: code_plan_v1
- Upstream Dependencies: Bridge_GRPO_preprint.md v0.1 (2026-12-19)

## Experiment Overview

- **Title**: Абляция способа оценки advantage, размера группы и β
- **Objective**: Первоочередное действие 3 (раздел 9): сравнить обычную нормировку на
  стандартное отклонение, mean-only и LOO; G ∈ {4, 8, 16}; β. Сравнивать при равных бюджетах и
  сохранять дисперсию градиентов, долю групп с одинаковой терминальной наградой и динамику J.
- **Hypothesis**: Черновик: на дискретной награде доля групп с одинаковой наградой растёт по мере
  обучения; нормировка на std усиливает сигнал от таких групп и смещает баланс «награда − KL».
- **Type**: training
- **Status**: planned

## Setup

- **Language/Framework**: Python 3.10+, PyTorch; CPU, один поток
- **Entry Command**: `uv run python -m bridge_grpo run --experiment 05_advantage_ablation`
- **Working Directory**: корень репозитория
- **Dependencies**: `pyproject.toml`
- **Environment**: CPU; 7 запусков обучения

## Inputs

| Input | Path | Description |
|-------|------|-------------|
| Матрица эксперимента | `configs/experiment/05_advantage_ablation.yaml` | по одному фактору от точки препринта: advantage ∈ {loo, group_mean, std_normalized}, G ∈ {4, 8, 16}, β ∈ {0,5; 1; 2} |
| Награда | `configs/reward/step_quadrant.yaml` | черновик: награда раздела 7.3 |
| Протоколы | `configs/train/paper_pilot.yaml` с overrides | при G = 4 и G = 16 число стартов 64 и 16: 256 траекторий на итерацию сохраняются |

## Expected Outputs

| Output | Path | Format | Success Criterion |
|--------|------|--------|------------------|
| Метрики запуска | `experiments/05_advantage_ablation/results/<run_id>/metrics.json` | JSON | есть `J`, `eta`, `kl`, `reward` |
| Диагностика оценки | `experiments/05_advantage_ablation/results/<run_id>/estimator.json` | JSON | дисперсия градиента по шагам времени; доля вырожденных групп; динамика J |
| Сводка | `experiments/05_advantage_ablation/summary.md` | Markdown | таблица факторов против η |

## Monitoring Configuration

- **Timeout**: 2 h
- **Monitor files**: `experiments/05_advantage_ablation/results/*/metrics.json`
- **Experiment type override**: training
- **Metric file**: `experiments/05_advantage_ablation/results/<run_id>/trace.json`
- **Metric key**: `J`

## Analysis Plan

- **Primary metric**: η; вторичные — дисперсия градиента и доля вырожденных групп
- **Success threshold**: не задан
- **Comparison**: точка препринта (LOO, G = 8, β = 1): η = 76,88 %

## Decisions Pending

- Сетка β: в препринте не задана (в матрице {0,5; 1; 2}).
- Полный факторный план или по одному фактору (в матрице — по одному).
- Зависящий от состояния бейслайн — отдельный эксперимент 07.
