# Code Experiment Plan

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: plan
- Origin Date: 2026-12-19
- Verification Status: UNVERIFIED
- Version Label: code_plan_v1
- Upstream Dependencies: Bridge_GRPO_preprint.md v0.1 (2026-12-19)

## Experiment Overview

- **Title**: Неопределённость: несколько seed и попарные доверительные интервалы
- **Objective**: Первоочередное действие 1 (раздел 9): финальная выборка до 100 000 стартов,
  сохранять попарные значения J; построить доверительные интервалы разностей Bridge-GRPO − AM и
  Bridge-GRPO − Doob Euler на общих случайных числах; оценивать политику на фиксированных
  валидационных стартах каждые 25–50 итераций.
- **Hypothesis**: Черновик, в препринте не регистрировалась: на гладкой награде 95 % ДИ разности
  η_Bridge-GRPO − η_AM лежит внутри ±0,05.
- **Type**: training
- **Status**: planned

## Setup

- **Language/Framework**: Python 3.10+, PyTorch; CPU, один поток на процесс
- **Entry Command**: `uv run python -m bridge_grpo run --experiment 03_seeds_pairwise_ci`
- **Working Directory**: корень репозитория
- **Dependencies**: `pyproject.toml`
- **Environment**: CPU; 25 запусков по ~30–60 с обучения каждый плюс оценка на 100 000 стартов

## Inputs

| Input | Path | Description |
|-------|------|-------------|
| Матрица эксперимента | `configs/experiment/03_seeds_pairwise_ci.yaml` | 5 seed × {Doob Euler, AM, Bridge-GRPO} на гладкой награде и {Doob Euler, Bridge-GRPO} на ступеньке |
| Награды | `configs/reward/smooth_tilt.yaml`, `configs/reward/step_quadrant.yaml` | обе награды препринта |
| Протоколы | `configs/train/paper_pilot.yaml`, `configs/eval/paper_pilot.yaml` с overrides | 100 000 стартов, `save_pairwise`, валидация каждые 25 итераций |

## Expected Outputs

| Output | Path | Format | Success Criterion |
|--------|------|--------|------------------|
| Метрики запуска | `experiments/03_seeds_pairwise_ci/results/<run_id>/metrics.json` | JSON | есть `J`, `se_J`, `eta` |
| Попарные значения | `experiments/03_seeds_pairwise_ci/results/<run_id>/pairwise_J.npy` | NPY | по одному значению J на тестовый старт |
| Валидационная кривая | `experiments/03_seeds_pairwise_ci/results/<run_id>/validation.json` | JSON | `J` на фиксированных стартах каждые 25 итераций |
| Сводка | `experiments/03_seeds_pairwise_ci/summary.md` | Markdown | таблица «mean ± SD по seed»; ДИ попарных разностей |

## Monitoring Configuration

- **Timeout**: 6 h
- **Monitor files**: `experiments/03_seeds_pairwise_ci/results/*/metrics.json`
- **Experiment type override**: training
- **Metric file**: `experiments/03_seeds_pairwise_ci/results/<run_id>/validation.json`
- **Metric key**: `J`

## Analysis Plan

- **Primary metric**: попарная разность J (и η) между методами на общих стартах и шумах
- **Success threshold**: черновик — см. Hypothesis
- **Comparison**: seed 42 из таблиц 1–2 препринта

## Decisions Pending

- Число seed: 3 или 5 (в матрице 5).
- Метод ДИ: парный t или бутстрэп по стартам.
- Интервал валидации: 25 или 50 итераций.
- Сравнение при равном wall-clock бюджете (раздел 8) — отдельный протокол; в матрицу не входит.
