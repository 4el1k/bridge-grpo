# Code Experiment Plan

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: plan
- Origin Date: 2026-12-19
- Verification Status: UNVERIFIED
- Version Label: code_plan_v1
- Upstream Dependencies: Bridge_GRPO_preprint.md v0.1 (2026-12-19)

## Experiment Overview

- **Title**: Разрывная награда — Bridge-GRPO без градиента награды
- **Objective**: Основной вопрос препринта (раздел 1): приближает ли групповой policy gradient
  оптимальный условный тильт предобученного моста при ступенчатой награде `R_step`.
- **Hypothesis**: Закрытие не менее 0,9 разрыва (η ≥ 0,9). Порог выбран заранее как проектный
  критерий; в запуске seed 42 он не выполнен (η = 76,88 %).
- **Type**: training
- **Status**: выполнен в ноутбуках, seed 42 (раздел 7, таблицы 2–3); этим репозиторием не воспроизведён

## Setup

- **Language/Framework**: Python 3.10+, PyTorch; CPU, один поток
- **Entry Command**: `uv run python -m bridge_grpo run --experiment 02_step_bridge_grpo`
- **Working Directory**: корень репозитория
- **Dependencies**: `pyproject.toml`
- **Environment**: CPU. В запуске seed 42 обучение Bridge-GRPO заняло 24,22 с.

## Inputs

| Input | Path | Description |
|-------|------|-------------|
| Матрица эксперимента | `configs/experiment/02_step_bridge_grpo.yaml` | 2 запуска: `doob_euler`, `bridge_grpo`. AM не запускается |
| Замороженный мост | `data/checkpoints/base.pt` | sha256: зафиксировать |
| Награда | `configs/reward/step_quadrant.yaml` | `R(x) = 1{x2 > 0} − 1{x1 < 0}` |
| Протоколы | `configs/train/paper_pilot.yaml`, `configs/eval/paper_pilot.yaml` | те же, что в эксперименте 01 |
| Эталон | `configs/reference/chain_tilt.yaml`, `configs/reference/pde_tilt.yaml` | `J_N*`; ∇log h |

## Expected Outputs

| Output | Path | Format | Success Criterion |
|--------|------|--------|------------------|
| Метрики запуска | `experiments/02_step_bridge_grpo/results/<run_id>/metrics.json` | JSON | есть `J`, `se_J`, `eta`, `tv_quad`, `quadrant_probs` |
| Поле управления | `experiments/02_step_bridge_grpo/results/<run_id>/fields.npz` | NPZ | `u` и `u*` на сетке при t = 0,5 |
| Конечные распределения | `experiments/02_step_bridge_grpo/results/<run_id>/endpoints.npz` | NPZ | сэмплы X_1; сэмплы Chain tilt и PDE tilt |
| Отчёт о запуске | `experiments/02_step_bridge_grpo/results/<run_id>/experiment_result.md` | Markdown, `exp_result_v1` | есть Material Passport |

## Monitoring Configuration

- **Timeout**: 60 min
- **Monitor files**: `experiments/02_step_bridge_grpo/results/*/metrics.json`
- **Experiment type override**: training
- **Metric file**: `experiments/02_step_bridge_grpo/results/<run_id>/trace.json`
- **Metric key**: `J`

## Analysis Plan

- **Primary metric**: η
- **Success threshold**: η ≥ 0,9
- **Comparison**: предыдущий запуск, seed 42 (раздел 7). Bridge-GRPO: η = 76,88 %, J = 0,03714,
  TV = 0,04011. Doob Euler: η = 88,88 %, J = 0,04443, TV = 0,03692. J_N* = 0,051170. Вероятность
  верхнего правого квадранта: GRPO 29,20 %, Chain tilt 30,25 %.
- **Масштаб разрыва**: J_N* − J(P) ≈ 0,06067 против 2,24254 на гладкой награде; SE(J) ≈ 0,007
  сопоставима с разностью J_Doob − J_GRPO ≈ 0,00728.

## Decisions Pending

- AM на гладком суррогате — отдельный эксперимент 06.
- Причины остаточного зазора (шум групповой оценки, точность MLP у поверхностей разрыва,
  дискретизация, ковариация политики) разделяются в экспериментах 04 и 05.
