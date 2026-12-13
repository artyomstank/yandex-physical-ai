"""Два навыка PPO для UR5e. Первый учится подходить, второй переносит чашку."""

from pathlib import Path
import json
import time

import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure

from physical_ai.curriculum import BoundedPolicy
from physical_ai.env import ManipulationEnv
from physical_ai.rl import load_rl, sha256


class Skills(nn.Module):
    """Отдельная линейная голова для подхода и ранее обученный актор для переноса."""

    def __init__(self, carry):
        super().__init__()
        self.carry = carry
        self.carry.requires_grad_(False)
        self.gain = nn.Parameter(torch.zeros(4))
        self.approach_only = False
        self.register_buffer("offset", torch.tensor([-0.002, 0.0, 0.010]))
        self.register_buffer("limit", torch.tensor([0.75, 0.75, 0.50, 1.0]))

    def forward(self, features):
        # Первые 32 признака ManipulationFeatures содержат состояние симулятора.
        cup = features[:, 22:25]
        error = cup + self.offset - features[:, 19:22]
        relative = torch.cat((torch.tanh(45 * error), torch.ones_like(error[:, :1])), 1)
        approach = self.limit * torch.tanh(self.gain * relative)
        if self.approach_only:
            return approach
        # Граница навыков определяется положением захвата, чашки и раскрытием пальцев.
        gap = features[:, 16:19] - cup
        near = (gap[:, 2] < 0.037) & (gap[:, :2].norm(dim=1) < 0.010)
        open_hand = features[:, 6:8].amin(dim=1) > 0.70
        start_side = (cup[:, 1] < 0) & (cup[:, 2] < 0.445)
        use_approach = start_side & open_hand & ~near
        return torch.where(use_approach[:, None], approach, self.carry(features))


class SkillPolicy(BoundedPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.mlp_extractor.policy_net = Skills(
            nn.Sequential(self.mlp_extractor.policy_net, self.action_net)
        )
        self.action_net = nn.Identity()
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )


class ApproachEnv(ManipulationEnv):
    """Вспомогательная награда за приближение к чашке с открытыми пальцами."""

    def step(self, action):
        prior = self.ee_target.copy()
        obs, _, done, truncated, info = super().step(action)
        target = obs[22:25] + [-0.002, 0.0, 0.010]
        progress = np.abs(prior - target) - np.abs(self.ee_target - target)
        reward = 80 * progress.sum() - 60 * max(0.044 - obs[6:8].mean(), 0.0)
        gap = obs[16:19] - obs[22:25]
        ready = gap[2] < 0.037 and np.linalg.norm(gap[:2]) < 0.010 and min(obs[6:8]) > 0.035
        info["is_success"] = bool(ready)
        return obs, float(reward + 10 * ready), done or ready, truncated, info


def train(source, out, seed=7, reach_steps=16384, place_steps=8192):
    started = time.monotonic()
    torch.set_num_threads(1)
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    old, meta = load_rl(source, "ur5e", "cup_plate")
    config = dict(source=str(source), source_sha256=meta["sha256"], seed=seed,
                  reach_steps=reach_steps, place_steps=place_steps,
                  reach_lr=0.01, place_lr=0.0002, reward_stage="place")
    (out / "config.json").write_text(json.dumps(config, indent=2))
    with ApproachEnv(max_steps=60) as env:
        model = PPO(
            SkillPolicy, env, policy_kwargs=dict(old.policy_kwargs, log_std_init=-1.85),
            learning_rate=config["reach_lr"], n_steps=256, batch_size=64,
            gamma=0.98, n_epochs=6, seed=seed, device="cpu"
        )
        actor = model.policy.mlp_extractor.policy_net
        actor.carry[0].load_state_dict(old.policy.mlp_extractor.policy_net.state_dict())
        actor.carry[1].load_state_dict(old.policy.action_net.state_dict())
        actor.approach_only = True
        model.set_logger(configure(str(out / "approach"), ["csv", "tensorboard"]))
        model.learn(reach_steps)
        print("Подход", actor.gain.detach(), model.policy.log_std.detach(), flush=True)
    actor.approach_only = False
    # Второй этап проходит с обычным сбросом и штатной наградой place.
    with ManipulationEnv(max_steps=180) as env:
        model.set_env(env)
        with torch.no_grad():
            model.policy.log_std.fill_(-3.8)
        model.policy.optimizer.state.clear()
        model.learning_rate = config["place_lr"]
        model._setup_lr_schedule()
        model.gamma = model.rollout_buffer.gamma = 0.995
        model.set_logger(configure(str(out), ["csv", "tensorboard"]))
        before = actor.gain.detach().clone()
        model.learn(place_steps)
        path = out / "last.zip"
        model.save(path)
        result = dict(
            schema=1, algorithm="PPO", robot="ur5e", task="cup_plate", seed=seed,
            timesteps=model.num_timesteps, reward_stage="place",
            parameter_delta_l2=float(torch.linalg.vector_norm(actor.gain.detach() - before)),
            sha256=sha256(path), config=config, seconds=time.monotonic()-started,
            gain=actor.gain.detach().tolist(),
        )
        path.with_suffix(".json").write_text(json.dumps(result, indent=2))
        print(result)
