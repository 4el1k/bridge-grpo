# Code Experiment Plan

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: plan
- Origin Date: 2026-12-19
- Verification Status: UNVERIFIED
- Version Label: code_plan_v1
- Upstream Dependencies: Bridge_GRPO_preprint.md v0.1 (2026-12-19)

## Experiment Overview

- **Title**: Мост на картинках - Bridge-GRPO с бюджетом в 3 раза больше, MNIST «2» → «3», 32×32
- **Objective**: Проверить, продолжает ли η расти после 400 итераций эксперимента 08.
- **Hypothesis**: При 1200 итерациях η выше, чем при 400, а доля троек не падает.
- **Type**: training
- **Status**: запланирован

## Setup

- **Language/Framework**: Python 3.10+, PyTorch; одна GPU
- **Entry Command**: `uv run python -m bridge_grpo run --experiment 09_mnist_2to3_budget`
- **Working Directory**: корень репозитория
- **Dependencies**: `pyproject.toml`
- **Предобучение**: `uv run python -m bridge_grpo pretrain --config mnist_2to3`

## Inputs

| Input | Path | Description |
|-------|------|-------------|
| Матрица эксперимента | `configs/experiment/09_mnist_2to3_budget.yaml` | `bridge_grpo`, 1200 итераций, один seed |
| Замороженный мост | `data/checkpoints/mnist_2to3.pt` | пишет команда `pretrain` |
| Данные | `data/mnist/` | MNIST, скачивается при первом запуске (11 МБ) |
| Награда | `configs/reward/ink_threshold.yaml` | `R(x) = 1{средняя яркость > порога}` |

## Expected Outputs

| Output | Path | Format | Success Criterion |
|--------|------|--------|------------------|
| Метрики | `experiments/09_mnist_2to3_budget/results/<run_id>/metrics.json` | JSON | есть `success`, `kl`, `J`, `J_star`, `eta`, `is_target` |
| Картинки | `experiments/09_mnist_2to3_budget/results/<run_id>/samples.png` | PNG | вход, базовый мост и GRPO на одинаковом шуме |
| Кривые | `experiments/09_mnist_2to3_budget/results/<run_id>/training.png` | PNG | доля успеха, KL и J |

## Эталон

Награда принимает значения 0 и 1. Поэтому верхняя граница J известна в любой размерности:

`J*(x0) = β · log(1 + p(x0) · (exp(1/β) − 1))`, где `p(x0) = P(R = 1 | x0)` для базового моста.

`J*` - верхняя граница по всем законам траекторий. Гауссовы шаги с фиксированной дисперсией при N = 30
ее не достигают, поэтому η = 1 недостижимо.

`p(x0)` оценивается по 1024 прогонам базового моста из каждого старта. При `p(x0)`, близком к нулю,
оценка `J*` занижена, а η завышена. Доля стартов без единого успеха записана в `starts_without_success`.

## Analysis Plan

- **Primary metric**: η
- **Success threshold**: не задан (черновик)
- **Контроль качества**: `is_target` - доля троек по классификатору; `success_and_target` - доля картинок, которые
  и получили награду, и остались тройкой; `border_ink` - яркость рамки в 3 пикселя, растет, если модель засвечивает фон;
  `frechet_to_tilt` - расстояние до сэмплов точного тильта (`frechet_floor` - его шумовой уровень)
- **Comparison**: эксперимент 08, тот же seed и те же тестовые старты; картинки и блок `base` - базовый мост на тех же стартах и шумах; η использует `p(x0)` из 1024 прогонов
- **Неопределенность**: `eta_interval` - бутстрэп по стартам; разброс между seed он не покрывает
- **Порог награды** подобран на обучающих двойках, тестовые двойки для этого не использованы

## Decisions Pending

- Порог η.
- Мост обучен на дисперсии σ²t(1−t), а цепь Эйлера шумнее на последних шагах. Сравнение с базовым мостом это не
  портит: эталон P - сама цепь Эйлера.
- AM на гладком суррогате яркости как бейзлайн.
