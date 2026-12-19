# Code Experiment Plan

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: plan
- Origin Date: [ISO 8601]
- Verification Status: UNVERIFIED
- Version Label: code_plan_v1
- Upstream Dependencies: [например, Bridge_GRPO_preprint.md v0.1]

## Experiment Overview

- **Title**: [название]
- **Objective**: [что проверяет эксперимент; ссылка на раздел препринта]
- **Hypothesis**: [ожидаемый результат и заранее выбранный порог, если он есть; иначе «черновик»]
- **Type**: training
- **Status**: [planned | running | done]

## Setup

- **Language/Framework**: Python 3.10+, PyTorch; CPU, один поток
- **Entry Command**: `uv run python -m bridge_grpo run --experiment [name]`
- **Working Directory**: корень репозитория
- **Dependencies**: `pyproject.toml`
- **Environment**: [CPU/GPU, память; время предыдущего запуска, если известно]

## Inputs

| Input | Path | Description |
|-------|------|-------------|
| Матрица эксперимента | `configs/experiment/[name].yaml` | состав запусков |
| Замороженный мост | `data/checkpoints/base.pt` | sha256: [зафиксировать] |
| Награда | `configs/reward/[reward].yaml` | [R(x)] |
| Протоколы | `configs/train/[train].yaml`, `configs/eval/[eval].yaml` | [бюджет, тестовый протокол] |
| Эталон | `configs/reference/chain_tilt.yaml`, `configs/reference/pde_tilt.yaml` | J_N*; поле ∇log h |

## Expected Outputs

| Output | Path | Format | Success Criterion |
|--------|------|--------|------------------|
| Метрики запуска | `experiments/[name]/results/<run_id>/metrics.json` | JSON | файл существует; есть `J`, `se_J`, `eta` |
| Кривая обучения | `experiments/[name]/results/<run_id>/trace.json` | JSON | `J` на обучающих батчах |
| Отчёт о запуске | `experiments/[name]/results/<run_id>/experiment_result.md` | Markdown, `exp_result_v1` | есть Material Passport |

## Monitoring Configuration

- **Timeout**: [длительность; по умолчанию 30 min]
- **Monitor files**: [`experiments/[name]/results/*/metrics.json`]
- **Experiment type override**: training
- **Metric file**: [`experiments/[name]/results/<run_id>/trace.json`]
- **Metric key**: [например, `J`]

## Analysis Plan

- **Primary metric**: [основная метрика]
- **Success threshold**: [заранее выбранный порог или «не задан»]
- **Comparison**: [бейзлайн, предыдущий запуск, теоретическое ожидание; числа со ссылкой]

## Decisions Pending

- [Проектные решения, которые должен принять автор.]
