# Code Experiment Plan

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: plan
- Origin Date: 2026-12-19
- Verification Status: UNVERIFIED
- Version Label: code_plan_v1
- Upstream Dependencies: Bridge_GRPO_preprint.md v0.1 (2026-12-19)

## Experiment Overview

- **Title**: Гладкая награда — Bridge-GRPO против Adjoint Matching при равном бюджете rollout'ов
- **Objective**: Контрольный вопрос препринта (раздел 1): достигает ли Bridge-GRPO на гладкой
  награде `R_smooth` точности AM без корректора при одинаковом числе rollout'ов.
- **Hypothesis**: Отставание Bridge-GRPO от AM по доле закрытого разрыва η не более 0,05. Порог
  выбран заранее; это проектный критерий, а не стандарт из литературы.
- **Type**: training
- **Status**: выполнен в ноутбуках, seed 42 (раздел 6, таблица 1); этим репозиторием не воспроизведён

## Setup

- **Language/Framework**: Python 3.10+, PyTorch; CPU, один поток
- **Entry Command**: `uv run python -m bridge_grpo run --experiment 01_smooth_am_vs_grpo`
- **Working Directory**: корень репозитория
- **Dependencies**: `pyproject.toml`
- **Environment**: CPU. В запуске seed 42 обучение контроллера заняло 32,46 с (Bridge-GRPO) и
  61,06 с (AM) без предобучения DSBM, расчёта сеточного эталона и тестирования.

## Inputs

| Input | Path | Description |
|-------|------|-------------|
| Матрица эксперимента | `configs/experiment/01_smooth_am_vs_grpo.yaml` | 3 запуска: `doob_euler`, `adjoint_matching`, `bridge_grpo` |
| Замороженный мост | `data/checkpoints/base.pt` | sha256 и режим предобучения не записаны — зафиксировать до публикации |
| Награда | `configs/reward/smooth_tilt.yaml` | `R(x) = log p_tilt(x) / p_1(x)`, веса (0; 0,2; 0,2; 0,6) |
| Протоколы | `configs/train/paper_pilot.yaml`, `configs/eval/paper_pilot.yaml` | 153 600 траекторий; 10 000 тестовых стартов; SNIS 128 × 128 |
| Эталон | `configs/reference/chain_tilt.yaml`, `configs/reference/pde_tilt.yaml` | `J_N*`; поле ∇log h для Doob Euler |

## Expected Outputs

| Output | Path | Format | Success Criterion |
|--------|------|--------|------------------|
| Метрики запуска | `experiments/01_smooth_am_vs_grpo/results/<run_id>/metrics.json` | JSON | файл существует; есть `reward`, `kl`, `J`, `se_J`, `eta`, `tv_quad`, `quadrant_probs`, `train_seconds` |
| Кривая обучения | `experiments/01_smooth_am_vs_grpo/results/<run_id>/trace.json` | JSON | `J` на обучающих батчах, окно 20 итераций |
| Отчёт о запуске | `experiments/01_smooth_am_vs_grpo/results/<run_id>/experiment_result.md` | Markdown, `exp_result_v1` | есть Material Passport |
| Численный эталон | `experiments/01_smooth_am_vs_grpo/results/reference/{chain_tilt,pde_tilt}/` | NPZ + JSON | `J_star`, `h`, `tilted_marginal`; отклонение массы записано |

## Monitoring Configuration

- **Timeout**: 60 min
- **Monitor files**: `experiments/01_smooth_am_vs_grpo/results/*/metrics.json`
- **Experiment type override**: training
- **Metric file**: `experiments/01_smooth_am_vs_grpo/results/<run_id>/trace.json`
- **Metric key**: `J`

## Analysis Plan

- **Primary metric**: η = (J − J(P)) / (J_N* − J(P))
- **Success threshold**: |η_Bridge-GRPO − η_AM| ≤ 0,05
- **Comparison**: предыдущий запуск, seed 42 (раздел 6, таблица 1). AM: η = 97,45 %, J = −0,60515,
  TV = 0,07771. Bridge-GRPO: η = 97,17 %, J = −0,61144, TV = 0,07813. Doob Euler: η = 99,23 %.
  J_N* = −0,548071. Время обучения 61,06 с против 32,46 с.
- **Оговорки препринта**: кривые сближены общими случайными числами; время относится к
  неоптимизированной реализации AM с явным якобианом; один запуск не доказывает статистическую
  эквивалентность.

## Decisions Pending

- Зафиксировать sha256 и режим предобучения `base.pt`.
- Перенести код из `notebooks/Bridge_GRPO_AM_comparison.ipynb` в `src/bridge_grpo/`.
