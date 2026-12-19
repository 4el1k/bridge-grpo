# Диффузионный мост для Push-T (предварительная версия)

Мост переводит план «стоять на месте» в план эксперта. Старт берется из данных, а не из шума.
Мост заморожен и готов к дообучению через GRPO: поверх него ставят добавку `u`.

## Качество

| Модель | Успех | Наложение с целью | Эпизодов |
|---|---|---|---|
| Этот мост, 5000 шагов обучения (3 минуты) | 67,4 ± 2,1 % | 0,981 | 500 |
| [lerobot/diffusion_pusht_keypoints](https://huggingface.co/lerobot/diffusion_pusht_keypoints), диффузия из шума | 71,0 % | 0,97 | 500 |

Успех - покрытие цели больше 95 % за 300 шагов. Начальные позиции одинаковые: seed среды 100000-100499.
Цифры второй модели взяты из ее карточки. Обучение еще идет, финальные веса заменят этот файл, формат не изменится.

Данные: [lerobot/pusht_keypoints](https://huggingface.co/datasets/lerobot/pusht_keypoints), 206 демонстраций, 25 650 кадров.

## Файлы

- `pusht_keypoints_bridge.pkl` - веса (EMA, float16), конфиг, статистика нормировки, метрики. Обычный `pickle` с numpy-массивами.
- `policy.py` - модель, загрузка, прогон моста с вероятностями шагов.
- `eval.py` - проверка в симуляторе `gym-pusht`.

Нужны `torch`, `numpy`, а для симулятора еще `gym-pusht` и `opencv-python`. Файл `.pkl` открывайте, только если доверяете источнику.

## Как устроен мост

    X_0 - текущая позиция толкателя, повторенная 16 раз
    X_1 - 16 следующих движений эксперта
    X_{n+1} = X_n + b(X_n, t_n, obs) dt + sigma * a_n,   a_n ~ N(dt * u, dt * I),   dt = 1 / 20

- Величины нормированы в [-1, 1], `sigma = 0.5`, шагов 20. Последний шаг без шума и без `u`.
- У исходного моста `u = 0`.
- Log-отношение шага `l_n = u * a_n - dt/2 |u|^2`, KL шага `dt/2 |u|^2`. Это те же формулы, что в Bridge-GRPO.

## Запуск

```python
import torch
from policy import load_policy, log_ratio_and_kl

bridge, payload = load_policy("pusht_keypoints_bridge.pkl", "cuda")
bridge.requires_grad_(False)

# Наблюдение в единицах среды (пиксели 0..512), два последних кадра: прошлый, потом текущий
obs = {
    "state": state,                          # [B, 2, 2]   позиция толкателя
    "environment_state": environment_state,  # [B, 2, 16]  8 точек буквы T
}
out = bridge.rollout(obs)
actions = out["actions"][:, :8]              # исполнять первые 8 из 16 движений
```

## Как подключить GRPO

```python
class Controller(torch.nn.Module):
    """Добавка u(x, x1_hat, t, obs). Нулевой последний слой: в начале мост не меняется."""

    def __init__(self, cond_dim, hidden=256):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(64 + 1 + cond_dim, hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, 32))
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, x1_hat, t, cond):
        time = torch.full((len(x), 1), t, device=x.device)
        return self.net(torch.cat([x.flatten(1), x1_hat.flatten(1), time, cond], 1)).view_as(x)

controller = Controller(bridge.config["dim"]).to(bridge.device)
out = bridge.rollout(obs, controller)        # случайные шаги, log_ratio и kl под текущей добавкой

# Обновление: log_ratio считают заново на сохраненных шагах, градиент идет только в controller
dt = 1 / bridge.config["n_steps"]
new = torch.stack([
    log_ratio_and_kl(controller(out["x"][n], out["x1_hat"][n], n * dt, out["cond"]), out["a"][n], dt)[0]
    for n in range(len(out["a"]))])
ratio = (new - out["log_ratio"]).exp()       # дальше advantage, clipping и loss, как в BridgeGRPO
```

Эпизод состоит из нескольких прогонов моста: 300 шагов среды по 8 движений, до 38 прогонов.
Награду дает симулятор: `info["coverage"]` после каждого шага, успех - `coverage > 0.95`. Градиента у нее нет.
Группу для GRPO собирают из эпизодов с одним и тем же `seed` среды. KL складывают по всем прогонам эпизода.
