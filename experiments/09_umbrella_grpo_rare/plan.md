# Code Experiment Plan

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: plan
- Origin Date: 2026-12-19
- Verification Status: UNVERIFIED
- Version Label: code_plan_v1
- Upstream Dependencies: Umbrella_RL_2D.md (2026-12-19), разделы 4–7; Bridge_GRPO_preprint.md v0.1 (2026-12-19)

## Experiment Overview

- **Title**: Umbrella-GRPO: бонус за энтропию состояний при редкой терминальной награде
- **Objective**: Проверить, увеличивает ли бонус за маловероятные состояния долю групп с разной
  наградой (`q_mix`) и ускоряет ли он рост исходного J при равном числе запросов награды.
- **Hypothesis**: Черновик: на диске `rare_disk_discovery` затухающий бонус даёт большую площадь
  под кривой исходного J, чем Bridge-GRPO, и не снижает финальный J. На `rare_disk` и
  `step_quadrant` сигнал есть с первых итераций, поэтому выигрыш там не ожидается.
- **Type**: training
- **Status**: planned

## Setup

- **Language/Framework**: Python 3.10+, PyTorch, NumPy; CPU, один поток
- **Entry Command**: `uv run python -m bridge_grpo run --experiment 09_umbrella_grpo_rare`
- **Working Directory**: корень репозитория
- **Dependencies**: `pyproject.toml`
- **Environment**: CPU; 45 запусков обучения. Время KDE и опорных траекторий не измерено

## Inputs

| Input | Path | Description |
|-------|------|-------------|
| Матрица эксперимента | `configs/experiment/09_umbrella_grpo_rare.yaml` | 5 seed × {без бонуса, постоянный, затухающий} × 3 награды |
| Замороженный мост | `data/checkpoints/base.pt` | sha256: зафиксировать |
| Награда-контроль | `configs/reward/step_quadrant.yaml` | разрывная, но не редкая |
| Редкий диск | `configs/reward/rare_disk.yaml` | центр моды, r = 0,22, c = 5 |
| Диск для обнаружения | `configs/reward/rare_disk_discovery.yaml` | p_base ≈ 1e-4, r = 0,35, c = 15; центр не выбран |
| Метод | `configs/method/umbrella_grpo.yaml` | бонус, расписание, KDE по опорным траекториям |
| Протоколы | `configs/train/paper_pilot.yaml`, `configs/eval/paper_pilot.yaml` с overrides | 153 600 запросов награды на запуск; валидация каждые 25 итераций |
| Эталон | `configs/reference/chain_tilt.yaml`, `configs/reference/gaussian_class.yaml` | J_N* — верхняя граница; оптимум класса гауссовских политик — достижимая цель |

## Expected Outputs

| Output | Path | Format | Success Criterion |
|--------|------|--------|------------------|
| Метрики запуска | `experiments/09_umbrella_grpo_rare/results/<run_id>/metrics.json` | JSON | есть `J`, `se_J`, доля попаданий (для дисков), число запросов награды и переходов |
| Валидационная кривая | `experiments/09_umbrella_grpo_rare/results/<run_id>/validation.json` | JSON | исходный `J` на фиксированных стартах, начиная с итерации 0 |
| Попарные значения | `experiments/09_umbrella_grpo_rare/results/<run_id>/pairwise_J.npy` | NPY | по одному значению J на тестовый старт |
| Диагностика групп | `experiments/09_umbrella_grpo_rare/results/<run_id>/estimator.json` | JSON | `q_mix` до бонуса; SD частей advantage: награда, KL, бонус |
| Эталон класса | `experiments/09_umbrella_grpo_rare/results/reference/` | JSON | `J_star_class`, вероятность попадания по стартам |
| Сводка | `experiments/09_umbrella_grpo_rare/summary.md` | Markdown | парные разности по seed, среднее и ДИ |

## Monitoring Configuration

- **Timeout**: черновик, 12 h; уточнить после короткого теста
- **Monitor files**: `experiments/09_umbrella_grpo_rare/results/*/metrics.json`
- **Experiment type override**: training
- **Metric file**: `experiments/09_umbrella_grpo_rare/results/<run_id>/validation.json`
- **Metric key**: `J`

## Analysis Plan

- **Primary metric**: нормированная площадь под кривой исходного J по числу запросов награды
- **Success threshold**: не задан; порог снижения финального J зафиксировать до подтверждающего запуска
- **Comparison**: парные разности с Bridge-GRPO внутри seed. Доля закрытого разрыва считается до
  оптимума класса, а не до J_N*

## Decisions Pending

- Центр `rare_disk_discovery`: калибровка на замороженном мосте, отдельно от обучения.
- Значения r = 0,35 и c = 15 выбраны на модельной задаче без drift. Проверить их по
  `gaussian_class` с настоящим мостом.
- Пилотная сетка α₀ ∈ {0,05; 0,15; 0,35}, δ ∈ {0,15; 0,30}. Пилотные seed не входят в матрицу.
- Число опорных траекторий M. При M = 256 число переходов на итерацию удваивается.
- Размер валидации: 1000 стартов × 8 продолжений — черновик.
- Порядок слияния с локальным патчем 08. Он тоже меняет `registry.py` и число экспериментов в тестах.
- Дополнительно вне матрицы: радиусы 0,15 и 0,35; диск на периферии с той же вероятностью;
  абляция с перекрёстной оценкой плотности внутри батча.
