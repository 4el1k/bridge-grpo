"""Legacy notebooks: the source from which ``src/`` is ported.

Files named in the appendix of [Bridge_GRPO_preprint.md](Bridge_GRPO_preprint.md):

| Ноутбук | Что содержит | Куда переносится |
|---|---|---|
| `TSBM_2D_AM_baseline.ipynb` | предобучение DSBM, сохранение `base.pt`, ранний AM-бейзлайн | `bridge_grpo.bridges`, `bridge_grpo.methods.adjoint_matching` |
| `Bridge_GRPO_AM_comparison.ipynb` | текущий протокол: AM, GRPO, численный эталон, обе награды | `bridge_grpo.trainer`, `methods.bridge_grpo`, `rewards`, `reference.snis` |
| `Bridge_GRPO_Kolmogorov.ipynb` | предыдущая версия: GRPO и обратное уравнение Колмогорова | `bridge_grpo.reference.kolmogorov` |

Ноутбуки не входят в репозиторий. Новая работа ведётся в `src/` и `configs/`; ноутбуки — только
для разведки и рисунков. `bridge_grpo.trainer` остаётся заглушкой, пока код не перенесён.
