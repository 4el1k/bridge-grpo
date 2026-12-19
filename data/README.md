# data

| Каталог | Содержимое | В git |
|---|---|---|
| `checkpoints/` | `base.pt` — замороженный мост: прямой дрифт, параметры смесей, число шагов Эйлера. Пишет `notebooks/TSBM_2D_AM_baseline.ipynb` (команда `python -m bridge_grpo pretrain --config tsbm_toy_8to4` — заглушка) | нет |
| `metrics/` | исходные CSV запусков пользователя: `metrics_smooth.csv`, `metrics_step.csv` (таблицы 1–2 препринта) | да |

Перед публикацией записать sha256 `base.pt` и режим его предобучения (pilot / full) в
`configs/bridge/tsbm_toy_8to4.yaml` — в препринте (раздел 5.1) они не зафиксированы.
