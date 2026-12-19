# Bridge-GRPO

KL-регуляризованное дообучение предобученного диффузионного моста под терминальную награду:
условный экспоненциальный тильт, Bridge-GRPO без градиента награды, бейзлайн Adjoint Matching,
численный эталон оптимального управления. Постановка, результаты и план — в
[Bridge_GRPO_preprint.md](Bridge_GRPO_preprint.md). Записка об энтропийном бонусе при редкой награде —
в [Umbrella_RL_2D.md](Umbrella_RL_2D.md).

## Структура

```
src/bridge_grpo/        пакет
  config.py             группы конфигов, матрицы экспериментов, RunSpec
  cli.py                python -m bridge_grpo {plan, run, validate, reference, pretrain}
  repro.py, report.py   протокол воспроизводимости ARS и его документы (Material Passport)
  io.py                 каталоги запусков, манифест, окружение
  trainer.py, metrics.py
  bridges/  rewards/  reference/  methods/
configs/                единственный источник параметров запуска (см. configs/README.md)
experiments/            план ARS code_plan_v1 + результаты на каждый эксперимент (см. experiments/README.md)
scripts/summarize.py    таблица метрик эксперимента
scripts/gaussian_class_toy.py   оптимум гауссовских политик на модельной задаче без drift
tests/                  unittest, torch не нужен
docs/umbrella_rl_2d.html  отчёт по записке Umbrella RL, открывается в браузере без сети
notebooks/ data/ figures/
pyproject.toml, uv.lock зависимости (uv)
```

## Быстрый старт

```bash
uv sync                                                      # окружение .venv по uv.lock
uv run pytest                                                # конфиги, реестр, пороги воспроизводимости, CLI
uv run python -m bridge_grpo plan --experiment 01_smooth_am_vs_grpo
uv run python -m bridge_grpo run  --experiment 01_smooth_am_vs_grpo --dry-run
uv run python -m bridge_grpo run  --experiment 01_smooth_am_vs_grpo
uv run python -m bridge_grpo validate --original <run_dir> --rerun <run_dir>
uv run python scripts/summarize.py --experiment 01_smooth_am_vs_grpo
```

## Соглашения

- Параметры запуска живут только в `configs/`; в коде их нет. Запуск = композиция именованных
  конфигов; идентификатор запуска `<method>[_<label>]_seed<seed>`, отпечаток — хеш конфигурации.
- `experiments/<name>/plan.md` — план в формате ARS experiment-agent (`code_plan_v1`). Поля,
  которых нет в препринте, помечены «черновик» и ждут решения автора.
- Результаты не перезаписываются. Каждый запуск пишет `config.json` (конфигурация, commit,
  версии пакетов), `metrics.json`, `experiment_result.md`.
- `validate` реализует раздел Reproducibility протокола ARS: класс детерминизма и пороги
  0 % / 5 % / 10 %. Статистическая интерпретация в отчёт не пишется — она остаётся за автором.
- Документы на русском, код и конфиги на английском.

## Статус модулей

| Модуль | Статус | Откуда переносить |
|---|---|---|
| `config`, `registry`, `repro`, `report`, `io`, `cli` | работает, покрыто тестами | — |
| `trainer`, `metrics` (кроме `gap_closed`) | заглушка | `notebooks/Bridge_GRPO_AM_comparison.ipynb` |
| `bridges/dsbm`, `bridges/nets` | заглушка | `notebooks/TSBM_2D_AM_baseline.ipynb` |
| `bridges/rollout`, `rewards/tilt`, `reference/snis` | заглушка | `notebooks/Bridge_GRPO_AM_comparison.ipynb` |
| `reference/grid`, `reference/kolmogorov` | заглушка | `notebooks/Bridge_GRPO_Kolmogorov.ipynb` |
| `methods/bridge_grpo`, `adjoint_matching`, `doob_euler` | заглушка | те же два ноутбука |
| `ram`, `awm`, `best_of_n`, `smc_steering` | только конфиг (`planned`) | см. `ref` в конфиге метода |
| `umbrella_grpo`, `rare_disk`, `rare_disk_discovery`, `gaussian_class` | только конфиг (`planned`) | написать по `Umbrella_RL_2D.md`, раздел 7 |

Заглушки не запускались: torch здесь не установлен, код ноутбуков не перенесён. `run` сообщает
об этом с кодом 2 и перечисляет, что не перенесено.

## Чекпоинт

`data/checkpoints/base.pt` пишется предобучением и в git не входит. До публикации зафиксировать
sha256 и режим предобучения (pilot / full) в `configs/bridge/tsbm_toy_8to4.yaml`.

## Зависимости

Проект управляется uv: зависимости в `pyproject.toml`, версии — в `uv.lock`. Добавление:
`uv add <package>`, для разработки `uv add --dev <package>`. Лок собран под Python ≥ 3.10 и
резолвит torch 2.16.0; если запуски ноутбуков шли на другой версии torch, закрепите её
(`uv add "torch==2.10.*"`).

## Архив `bridges.zip`

Двенадцать серий архива — отдельная линия (навигация, маргинальный тильт с корректором TSBM,
исследование, ветвление). В планы выше они не входят. Куда переносить при необходимости:

| Серии архива | Содержимое | Модуль (создавать при переносе) |
|---|---|---|
| 01–02 | GRPO против AM на гладкой и ступенчатой награде, другой бюджет | `methods/bridge_grpo`, `methods/adjoint_matching` |
| 03–04, 06–08 | навигация с препятствиями, branching, NDM, деревья, control variates | `tasks/navigation`, `methods/branching`, `methods/variance_reduction` |
| 05 (tilt), 09–12 | маргинальный тильт с корректором, исследование (EA) | `methods/tsbm`, `methods/exploration` |
