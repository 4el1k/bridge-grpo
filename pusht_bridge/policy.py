"""Политика для Push-T: диффузионный мост на трансформере (DiT).

Вход: 2 последних наблюдения. Выход: кусок из 16 действий, исполняют первые 8.

Вариант выбирает поле config["kind"]:
    bridge BridgePolicy, диффузионный мост: из плана «стоять на месте» в план эксперта;
    ddpm   DiffusionPolicy, диффузия из шума: 100 шагов, модель предсказывает шум;
    flow   Policy, flow matching из шума.

Flow matching. Время t идет от 1 (шум) к 0 (действия), как в Flow-GRPO (arXiv:2505.05470):
    x_t = (1 - t) * действия + t * шум,   модель предсказывает v = шум - действия.

Наблюдение - словарь тензоров в единицах среды (пиксели 0..512):
    state              [B, 2, 2]          позиция агента
    environment_state  [B, 2, 16]         ключевые точки фигуры (модель keypoints)
    image              [B, 2, 96, 96, 3]  uint8 RGB (модель image)
Второй размер - время: сначала прошлый кадр, потом текущий.
"""

import math
import pickle

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        freqs = torch.exp(-math.log(10000) * torch.arange(128, device=t.device) / 128)
        angles = 1000 * t[:, None] * freqs[None]
        return self.mlp(torch.cat([angles.cos(), angles.sin()], dim=-1))


class Block(nn.Module):
    """Блок трансформера. Условие управляет сдвигом, масштабом и весом ветвей (adaLN-Zero)."""

    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim), nn.Dropout(dropout)
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def attention(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.out(x.transpose(1, 2).reshape(b, n, d))

    def forward(self, x, cond):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(cond)[:, None].chunk(6, dim=-1)
        x = x + gate1 * self.attention(self.norm1(x) * (1 + scale1) + shift1)
        return x + gate2 * self.mlp(self.norm2(x) * (1 + scale2) + shift2)


class ImageEncoder(nn.Module):
    """ResNet-18 с GroupNorm. Spatial softmax дает координаты 32 признаков на кадре."""

    def __init__(self, crop, keypoints=32):
        super().__init__()
        from torchvision.models import resnet18

        net = resnet18(weights=None, norm_layer=lambda c: nn.GroupNorm(c // 16, c))
        self.crop = crop
        self.backbone = nn.Sequential(*list(net.children())[:-2])
        self.to_maps = nn.Conv2d(512, keypoints, 1)
        self.out_dim = 2 * keypoints

    def crop_images(self, image):
        """В обучении окно случайное и общее для кадров одного примера, иначе - по центру."""
        b, _, h, w, _ = image.shape
        c = self.crop
        if self.training:
            top = torch.randint(0, h - c + 1, (b,), device=image.device)
            left = torch.randint(0, w - c + 1, (b,), device=image.device)
        else:
            top = torch.full((b,), (h - c) // 2, device=image.device)
            left = torch.full((b,), (w - c) // 2, device=image.device)
        step = torch.arange(c, device=image.device)
        rows = (top[:, None] + step)[:, :, None]
        cols = (left[:, None] + step)[:, None, :]
        index = torch.arange(b, device=image.device)[:, None, None]
        return image.transpose(0, 1)[:, index, rows, cols].transpose(0, 1)

    def forward(self, image):
        b, s = image.shape[:2]
        x = self.crop_images(image).flatten(0, 1).permute(0, 3, 1, 2).float() / 127.5 - 1
        maps = self.to_maps(self.backbone(x.contiguous(memory_format=torch.channels_last)))
        h, w = maps.shape[-2:]
        prob = maps.flatten(2).float().softmax(-1).view(b * s, -1, h, w)
        ys = torch.linspace(-1, 1, h, device=x.device)
        xs = torch.linspace(-1, 1, w, device=x.device)
        points = torch.cat([(prob.sum(2) * xs).sum(-1), (prob.sum(3) * ys).sum(-1)], dim=-1)
        return points.view(b, s, -1)


class Policy(nn.Module):
    def __init__(self, config, stats):
        super().__init__()
        self.config = dict(config)
        c = self.config
        dim = c["dim"]
        for name, value in stats.items():
            self.register_buffer(f"stat_{name}", torch.as_tensor(np.asarray(value), dtype=torch.float32))

        if c["obs"] == "image":
            self.image_encoder = ImageEncoder(c["crop"])
            frame_dim = self.image_encoder.out_dim + 2
        else:
            frame_dim = 18
        self.obs_mlp = nn.Sequential(
            nn.Linear(c["obs_steps"] * frame_dim, 2 * dim), nn.SiLU(), nn.Linear(2 * dim, dim)
        )
        self.time_embedding = TimeEmbedding(dim)
        self.action_in = nn.Linear(c["action_dim"], dim)
        self.position = nn.Parameter(torch.randn(1, c["horizon"], dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim, c["heads"], c["dropout"]) for _ in range(c["depth"])])
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.action_out = nn.Linear(dim, c["action_dim"])
        for layer in (self.final_ada[1], self.action_out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    @property
    def device(self):
        return self.position.device

    # Нормировка в [-1, 1] по минимуму и максимуму обучающей выборки.
    def normalize(self, name, x):
        low, high = getattr(self, f"stat_{name}_min"), getattr(self, f"stat_{name}_max")
        return 2 * (x.float() - low) / (high - low) - 1

    def to_env_action(self, x):
        """Переводит нормированные действия в координаты среды."""
        low, high = self.stat_action_min, self.stat_action_max
        return (x.float().clamp(-1, 1) + 1) / 2 * (high - low) + low

    def encode(self, obs):
        """Наблюдение -> вектор условия [B, dim]. Его достаточно посчитать один раз на генерацию."""
        state = self.normalize("state", obs["state"])
        if self.config["obs"] == "image":
            frame = self.image_encoder(obs["image"])
        else:
            frame = self.normalize("environment_state", obs["environment_state"])
        return self.obs_mlp(torch.cat([frame, state], dim=-1).flatten(1))

    def velocity(self, x, t, cond):
        """Скорость v(x_t, t). t - число или тензор [B]."""
        t = torch.as_tensor(t, dtype=torch.float32, device=x.device).expand(len(x))
        cond = cond + self.time_embedding(t)
        h = self.action_in(x) + self.position
        for block in self.blocks:
            h = block(h, cond)
        shift, scale = self.final_ada(cond)[:, None].chunk(2, dim=-1)
        return self.action_out(self.norm(h) * (1 + scale) + shift).float()

    def forward(self, obs, action):
        """Ошибка flow matching. Сдвиг t к шуму: Beta(1.5, 1)."""
        data = self.normalize("action", action)
        noise = torch.randn_like(data)
        t = torch.rand(len(data), device=data.device) ** (1 / 1.5)
        x = (1 - t[:, None, None]) * data + t[:, None, None] * noise
        return F.mse_loss(self.velocity(x, t, self.encode(obs)), noise - data)

    def initial_noise(self, obs, generator=None):
        shape = (len(obs["state"]), self.config["horizon"], self.config["action_dim"])
        return torch.randn(shape, device=self.device, generator=generator)

    @torch.no_grad()
    def sample_ode(self, obs, steps=10, noise=None, generator=None):
        """Метод Эйлера. Возвращает действия [B, 16, 2] в координатах среды."""
        cond = self.encode(obs)
        x = self.initial_noise(obs, generator) if noise is None else noise
        times = time_grid(steps)
        for t, t_next in zip(times[:-1], times[1:]):
            x = x + (t_next - t) * self.velocity(x, t, cond)
        return self.to_env_action(x)

    @torch.no_grad()
    def sample_sde(self, obs, steps=10, noise_level=0.7, noise=None, generator=None):
        """Стохастический сэмплер Flow-GRPO.

        Шаги 0..steps-2 гауссовы, у каждого есть лог-вероятность.
        Последний шаг (t -> 0) без шума, в отношение вероятностей он не входит.

        Возвращает словарь, K = steps - 1:
            actions    [B, 16, 2]         действия в координатах среды
            states     [steps+1, B, 16, 2] x_t от шума до результата
            times      [steps+1]          значения t
            noises     [K, B, 16, 2]      случайные шаги
            log_probs  [K, B]             лог-вероятность шага, сумма по 16*2 координатам
        """
        cond = self.encode(obs)
        x = self.initial_noise(obs, generator) if noise is None else noise
        times = time_grid(steps)
        states, noises, log_probs = [x], [], []
        for i in range(steps):
            v = self.velocity(x, times[i], cond)
            if i == steps - 1:
                x = x + (times[i + 1] - times[i]) * v
            else:
                mean, std = sde_step(x, v, times, i, noise_level)
                eps = torch.randn(x.shape, device=x.device, generator=generator)
                x = mean + std * eps
                noises.append(eps)
                log_probs.append(gaussian_log_prob(x, mean, std))
            states.append(x)
        return {
            "actions": self.to_env_action(x),
            "states": torch.stack(states),
            "times": torch.tensor(times),
            "noises": torch.stack(noises),
            "log_probs": torch.stack(log_probs),
        }

    def sde_log_prob(self, cond, states, i, steps=10, noise_level=0.7):
        """Лог-вероятность уже сделанного шага i при текущих весах. Градиент проходит.

        cond = policy.encode(obs), states - из sample_sde. Возвращает log_prob [B], mean, std.
        """
        times = time_grid(steps)
        mean, std = sde_step(states[i], self.velocity(states[i], times[i], cond), times, i, noise_level)
        return gaussian_log_prob(states[i + 1], mean, std), mean, std


class DiffusionPolicy(Policy):
    """DDPM с косинусным расписанием. Модель предсказывает шум eps:

        x_k = sqrt(a_k) * действия + sqrt(1 - a_k) * eps,   k = 0..99.

    sample_ode - детерминированный DDIM. sample_sde с noise_level = 1 и steps = 100 - исходный DDPM,
    с меньшим числом шагов - стохастический DDIM. Лог-вероятности шагов считаются точно.
    """

    def __init__(self, config, stats):
        super().__init__(config, stats)
        n = self.config["train_steps"]
        f = torch.cos((torch.arange(n + 1, dtype=torch.float64) / n + 0.008) / 1.008 * math.pi / 2) ** 2
        betas = (1 - f[1:] / f[:-1]).clamp(max=0.999)
        self.register_buffer("stat_alphas", torch.cumprod(1 - betas, 0).float(), persistent=False)

    def predict_noise(self, x, k, cond):
        return self.velocity(x, (k + 1) / self.config["train_steps"], cond)

    def forward(self, obs, action):
        data = self.normalize("action", action)
        noise = torch.randn_like(data)
        k = torch.randint(self.config["train_steps"], (len(data),), device=data.device)
        a = self.stat_alphas[k][:, None, None]
        return F.mse_loss(self.predict_noise(a.sqrt() * data + (1 - a).sqrt() * noise, k, self.encode(obs)), noise)

    def step_levels(self, steps):
        """Номера шагов шума от последнего к первому."""
        n = self.config["train_steps"]
        return [round(n - i * n / steps) - 1 for i in range(steps)]

    def step(self, x, levels, i, cond, noise_level):
        """Среднее и разброс перехода от levels[i] к levels[i + 1]. На последнем шаге разброс равен 0."""
        a = self.stat_alphas[levels[i]].double()
        a_next = self.stat_alphas[levels[i + 1]].double() if i + 1 < len(levels) else torch.ones_like(a)
        std = noise_level * ((1 - a_next) / (1 - a) * (1 - a / a_next)).sqrt()
        eps = self.predict_noise(x, torch.tensor(float(levels[i]), device=x.device), cond)
        data = ((x - (1 - a).sqrt().float() * eps) / a.sqrt().float()).clamp(-1, 1)
        eps = (x - a.sqrt().float() * data) / (1 - a).sqrt().float()
        return a_next.sqrt().float() * data + (1 - a_next - std**2).clamp(min=0).sqrt().float() * eps, std.item()

    @torch.no_grad()
    def sample_ode(self, obs, steps=10, noise=None, generator=None):
        cond, levels = self.encode(obs), self.step_levels(steps)
        x = self.initial_noise(obs, generator) if noise is None else noise
        for i in range(steps):
            x, _ = self.step(x, levels, i, cond, 0.0)
        return self.to_env_action(x)

    @torch.no_grad()
    def sample_sde(self, obs, steps=10, noise_level=1.0, noise=None, generator=None):
        cond, levels = self.encode(obs), self.step_levels(steps)
        x = self.initial_noise(obs, generator) if noise is None else noise
        states, noises, log_probs = [x], [], []
        for i in range(steps):
            x, std = self.step(x, levels, i, cond, noise_level)
            if i < steps - 1:
                mean, eps = x, torch.randn(x.shape, device=x.device, generator=generator)
                x = mean + std * eps
                noises.append(eps)
                log_probs.append(gaussian_log_prob(x, mean, std))
            states.append(x)
        return {
            "actions": self.to_env_action(x),
            "states": torch.stack(states),
            "times": torch.tensor([(k + 1) / self.config["train_steps"] for k in levels] + [0.0]),
            "noises": torch.stack(noises),
            "log_probs": torch.stack(log_probs),
        }

    def sde_log_prob(self, cond, states, i, steps=10, noise_level=1.0):
        mean, std = self.step(states[i], self.step_levels(steps), i, cond, noise_level)
        return gaussian_log_prob(states[i + 1], mean, std), mean, std


class BridgePolicy(Policy):
    """Диффузионный мост между двумя распределениями планов.

    X_0 - план «стоять на месте»: текущая позиция агента, повторенная 16 раз.
    X_1 - план эксперта. Все величины нормированы в [-1, 1].

        dX = b(X, t, obs) dt + sigma dW,   b = (x1_hat - X) / (1 - t),

    x1_hat предсказывает сеть. Время идет от 0 к 1, шагов n_steps (N), dt = 1 / N. Шаг цепи:

        X_{n+1} = X_n + b dt + sigma * a_n,   a_n ~ N(dt * u, dt * I).

    u - добавка контроллера, у исходного моста u = 0. Последний шаг без шума и без u: X_N = x1_hat.
    """

    def __init__(self, config, stats):
        super().__init__(config, stats)
        n, sigma = self.config["n_steps"], self.config["sigma"]
        # Дисперсия X_n при известных концах для цепи Эйлера с N шагами
        variance = [0.0]
        for k in range(n - 1):
            variance.append((1 - 1 / (n - k)) ** 2 * variance[-1] + sigma**2 / n)
        self.register_buffer("stat_variance", torch.tensor(variance, dtype=torch.float32), persistent=False)

    def start(self, obs):
        """X_0: текущая позиция агента в единицах действий."""
        return self.normalize("action", obs["state"][:, -1:]).expand(-1, self.config["horizon"], -1)

    def endpoint(self, x, n, x0, cond):
        """x1_hat(X_n, t_n). n - номер шага, число или тензор [B]."""
        t = torch.as_tensor(n, device=x.device) / self.config["n_steps"]
        return x0 + self.stat_shift_std * self.velocity(x, t, cond)

    def forward(self, obs, action):
        x0, x1 = self.start(obs), self.normalize("action", action)
        n = torch.randint(self.config["n_steps"], (len(x1),), device=x1.device)
        t = (n / self.config["n_steps"])[:, None, None]
        x = (1 - t) * x0 + t * x1 + self.stat_variance[n][:, None, None].sqrt() * torch.randn_like(x1)
        return F.mse_loss(self.endpoint(x, n, x0, self.encode(obs)) / self.stat_shift_std, x1 / self.stat_shift_std)

    @torch.no_grad()
    def rollout(self, obs, controller=None, generator=None):
        """Один прогон моста на каждое наблюдение. K = N - 1 случайных шагов.

        controller(x, x1_hat, t, cond) -> u [B, 16, 2], без него идет исходный мост.
        Возвращает словарь:
            actions    [B, 16, 2]       действия в координатах среды
            cond       [B, dim]         вектор наблюдения
            x          [K, B, 16, 2]    состояния X_n
            x1_hat     [K, B, 16, 2]    предсказанные концы
            a          [K, B, 16, 2]    случайные шаги a_n
            log_ratio  [K, B]           log pi_u / pi_0 каждого шага
            kl         [K, B]           точный KL каждого шага
        """
        n_steps, sigma = self.config["n_steps"], self.config["sigma"]
        dt, cond, x0 = 1 / n_steps, self.encode(obs), self.start(obs)
        x, rows = x0, {key: [] for key in ("x", "x1_hat", "a", "log_ratio", "kl")}
        for n in range(n_steps - 1):
            x1_hat = self.endpoint(x, n, x0, cond)
            u = torch.zeros_like(x) if controller is None else controller(x, x1_hat, n * dt, cond)
            a = dt * u + math.sqrt(dt) * torch.randn(x.shape, device=x.device, generator=generator)
            log_ratio, kl = log_ratio_and_kl(u, a, dt)
            for key, value in zip(rows, (x, x1_hat, a, log_ratio, kl)):
                rows[key].append(value)
            x = x + (x1_hat - x) / (n_steps - n) + sigma * a
        x = self.endpoint(x, n_steps - 1, x0, cond)
        return {"actions": self.to_env_action(x), "cond": cond, **{k: torch.stack(v) for k, v in rows.items()}}

    def sample_ode(self, obs, steps=None, noise=None, generator=None):
        """У моста одна процедура генерации, случайная. Имя общее с другими вариантами."""
        return self.rollout(obs, generator=generator)["actions"]

    def sample_sde(self, obs, steps=None, noise_level=None, noise=None, generator=None):
        return self.rollout(obs, generator=generator)


def log_ratio_and_kl(u, a, dt):
    """l = u * a - dt/2 |u|^2 и KL = dt/2 |u|^2, суммы по 16 * 2 координатам. Градиент по u проходит."""
    kl = 0.5 * dt * u.square().sum((-2, -1))
    return (u * a).sum((-2, -1)) - kl, kl


def make_policy(config, stats):
    return {"bridge": BridgePolicy, "ddpm": DiffusionPolicy}.get(config.get("kind"), Policy)(config, stats)


def time_grid(steps):
    return [1 - i / steps for i in range(steps)] + [0.0]


def sde_step(x, v, times, i, noise_level):
    """Среднее и разброс гауссова шага x_t -> x_{t_next}, формула Flow-GRPO.

    sigma_t = noise_level * sqrt(t / (1 - t)). В точке t = 1 знаменатель берут из следующего t.
    """
    t, t_next = times[i], times[i + 1]
    dt = t_next - t
    sigma = noise_level * math.sqrt(t / (1 - (t if t < 1 else t_next)))
    mean = x + (v + sigma**2 / (2 * t) * (x + (1 - t) * v)) * dt
    return mean, sigma * math.sqrt(-dt)


def gaussian_log_prob(x, mean, std):
    """Логарифм плотности N(mean, std^2), сумма по действиям и координатам."""
    return (-((x - mean) ** 2) / (2 * std**2) - math.log(std) - 0.5 * math.log(2 * math.pi)).sum((-2, -1))


def save_policy(path, config, stats, weights, metrics):
    """Пишет обычный словарь: числа, строки и numpy-массивы."""
    payload = {
        "format": 1,
        "config": dict(config),
        "stats": {k: np.asarray(v, dtype=np.float32) for k, v in stats.items()},
        "weights": {k: v.detach().float().cpu().numpy() for k, v in weights.items() if not k.startswith("stat_")},
        "metrics": metrics,
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=4)


def load_policy(path, device="cpu"):
    """Возвращает (policy, payload). Открывайте только файлы из доверенного источника."""
    with open(path, "rb") as f:
        payload = pickle.load(f)
    policy = make_policy(payload["config"], payload["stats"])
    weights = {k: torch.from_numpy(v.copy()) for k, v in payload["weights"].items()}
    missing, unexpected = policy.load_state_dict(weights, strict=False)
    assert not unexpected and all(k.startswith("stat_") for k in missing), (missing, unexpected)
    return policy.to(device).eval(), payload
