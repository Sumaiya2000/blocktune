"""All block-limit policies share one interface: recommend(state_dict) -> limit in WU.

state_dict keys are the ones produced by BlockWeightEnv._state_dict() / make_obs().
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

from src.env import action_to_limit, make_obs


class StaticPolicy:
    name = "static_4M"

    def __init__(self, cfg):
        self.limit = float(cfg["simulator"]["base_limit_wu"])

    def reset(self):
        pass

    def recommend(self, s: dict) -> float:
        return self.limit


class RulePolicy:
    """Elastic controller (in the spirit of BCH's ABLA / Monero's median rule):
    grow the limit when blocks are full and a backlog exists, shrink it when blocks are empty."""
    name = "rule_adaptive"

    def __init__(self, cfg):
        r = cfg["rule_baseline"]
        self.r = r
        self.base = float(cfg["simulator"]["base_limit_wu"])
        self.lo = float(cfg["simulator"]["min_limit_wu"])
        self.hi = float(cfg["simulator"]["max_limit_wu"])

    def reset(self):
        pass

    def recommend(self, s: dict) -> float:
        limit = s["last_limit_wu"]
        backlog_blocks = s["mempool_wu"] / self.base
        if s["last_util"] >= self.r["util_high"] and backlog_blocks > self.r["backlog_blocks"]:
            limit *= 1 + self.r["step_up"]
        elif s["last_util"] < self.r["util_low"]:
            limit *= 1 - self.r["step_down"]
        return float(np.clip(limit, self.lo, self.hi))


class LSTMPolicy:
    """Deep-learning baseline: an LSTM forecasts next-block demand (WU) from the last
    `window` observations, then the limit is provisioned as forecast*(1+margin) + clear*backlog."""
    name = "lstm_forecast"

    def __init__(self, cfg, model_path: str | Path):
        import torch

        from src.dl_baseline import LSTMForecaster

        d = cfg["dl_baseline"]
        self.cfg = cfg
        self.base = float(cfg["simulator"]["base_limit_wu"])
        self.lo = float(cfg["simulator"]["min_limit_wu"])
        self.hi = float(cfg["simulator"]["max_limit_wu"])
        self.window, self.margin, self.clear = d["window"], d["margin"], d["backlog_clear"]
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        self.model = LSTMForecaster(ckpt["n_features"], ckpt["hidden_size"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.torch = torch
        self.hist: deque = deque(maxlen=self.window)

    def reset(self):
        self.hist.clear()

    def forecast_wu(self, s: dict) -> float:
        obs = make_obs(s, self.base)
        self.hist.append(obs)
        seq = list(self.hist)
        while len(seq) < self.window:  # pad by repeating the oldest state
            seq.insert(0, seq[0])
        x = self.torch.tensor(np.array(seq)[None], dtype=self.torch.float32)
        with self.torch.no_grad():
            pred = float(self.model(x).item())
        return max(pred, 0.0) * self.base

    def recommend(self, s: dict) -> float:
        f = self.forecast_wu(s)
        limit = f * (1 + self.margin) + self.clear * s["mempool_wu"]
        return float(np.clip(limit, self.lo, self.hi))


class RLPolicy:
    def __init__(self, cfg, model_path: str | Path):
        from stable_baselines3 import PPO, SAC

        self.base = float(cfg["simulator"]["base_limit_wu"])
        model_path = Path(model_path)
        self.name = model_path.stem
        algo = PPO if "ppo" in self.name.lower() else SAC
        self.model = algo.load(str(model_path), device="cpu")

    def reset(self):
        pass

    def recommend(self, s: dict) -> float:
        a, _ = self.model.predict(make_obs(s, self.base), deterministic=True)
        return action_to_limit(float(np.asarray(a).reshape(-1)[0]), self.base)


def load_all_policies(cfg, models_dir: str | Path) -> list:
    """Static + rule + (LSTM if trained) + every RL model found in models/."""
    models_dir = Path(models_dir)
    pols = [StaticPolicy(cfg), RulePolicy(cfg)]
    lstm = models_dir / "lstm_forecaster.pt"
    if lstm.exists():
        pols.append(LSTMPolicy(cfg, lstm))
    for p in sorted(models_dir.glob("rl_*.zip")):
        pols.append(RLPolicy(cfg, p))
    return pols


def run_episode(env, policy, day_index: int, episode_seed: int):
    """Roll out one policy on one (day, seed). Returns summary dict and per-block history."""
    from src.env import limit_to_action

    env.reset(options={"day_index": day_index, "episode_seed": episode_seed})
    policy.reset()
    done = False
    while not done:
        limit = policy.recommend(env._state_dict())
        _, _, done, _, _ = env.step([limit_to_action(limit, env.base)])
    return env.episode_summary(), env.history
