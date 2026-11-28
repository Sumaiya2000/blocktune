"""Gymnasium environment: each step the agent sets the weight limit for the next block."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd

from src.simulator import DayProfile, MempoolSimulator

OBS_NAMES = [
    "log_backlog_blocks",   # log1p(mempool WU / 4M)
    "log_mempool_tx",       # log1p(tx count) / 12
    "arrived_blocks",       # WU that arrived during the last interval / 4M
    "ema_arrived_blocks",   # smoothed arrivals / 4M
    "last_utilization",     # block WU / limit of the last block
    "last_limit_log2",      # log2(limit / 4M) / 2  -> [-1, 1]
    "fee_median",           # log1p(median mempool fee rate, sat/vB) / 6
    "fee_boundary",         # log1p(fee rate at the 4M WU boundary, sat/vB) / 6
    "last_conf_hours",      # mean confirmation time of the last block (hours, clipped)
    "tod_sin",
    "tod_cos",
]


def action_to_limit(a: float, base: float) -> float:
    """a in [-1, 1] -> limit in [base/4, base*4] on a log scale (1M ... 16M WU)."""
    return float(base * 2.0 ** (2.0 * float(np.clip(a, -1, 1))))


def limit_to_action(limit: float, base: float) -> float:
    return float(np.clip(np.log2(limit / base) / 2.0, -1, 1))


def make_obs(s: dict, base: float) -> np.ndarray:
    """Build the observation vector from a plain dict of network quantities.

    Keys: mempool_wu, mempool_tx, arrived_wu, ema_arrived_wu, last_util,
          last_limit_wu, fee_median_satvb, fee_boundary_satvb, last_conf_min, tod (0..1)
    """
    tod = 2 * np.pi * s.get("tod", 0.0)
    return np.array([
        np.log1p(s["mempool_wu"] / base),
        np.log1p(s["mempool_tx"]) / 12.0,
        min(s["arrived_wu"] / base, 10.0),
        min(s["ema_arrived_wu"] / base, 10.0),
        float(np.clip(s["last_util"], 0, 1)),
        float(np.clip(np.log2(max(s["last_limit_wu"], 1) / base) / 2.0, -1, 1)),
        np.log1p(max(s["fee_median_satvb"], 0)) / 6.0,
        np.log1p(max(s["fee_boundary_satvb"], 0)) / 6.0,
        min(s["last_conf_min"] / 60.0, 24.0),
        np.sin(tod),
        np.cos(tod),
    ], dtype=np.float32)


def compute_reward(res, prev_limit: float, base: float, fee_ref_btc: float, rw: dict,
                   subsidy: float = 3.125) -> float:
    revenue = (res.expected_revenue_btc - subsidy) / fee_ref_btc   # fee gain minus stale loss
    util = res.utilization
    backlog = min(res.backlog_wu / base, 20.0) / 5.0                 # blocks of waiting tx
    size_cost = max(0.0, res.limit_wu / base - 1.0) ** 2             # node / bandwidth burden
    smooth = abs(res.limit_wu - prev_limit) / base
    return float(
        rw["w_rev"] * np.clip(revenue, -5, 5)
        + rw["w_util"] * util
        - rw["w_wait"] * backlog
        - rw["w_size"] * size_cost
        - rw["w_smooth"] * smooth
    )


class BlockWeightEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, days: pd.DataFrame, cfg: dict, seed: int = 0, fixed_seeds=None):
        super().__init__()
        self.cfg = cfg
        self.sim_cfg = cfg["simulator"]
        self.rw = cfg["reward"]
        self.base = float(self.sim_cfg["base_limit_wu"])
        self.days = days.reset_index(drop=True)
        self.sim = MempoolSimulator(self.sim_cfg)
        self.rng = np.random.default_rng(seed)
        self.fixed_seeds = list(fixed_seeds) if fixed_seeds is not None else None
        self._ep = 0
        self.observation_space = gym.spaces.Box(-2.0, 30.0, shape=(len(OBS_NAMES),), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

    # --------------------------------------------------------------------
    def _state_dict(self):
        fee_med, fee_bnd = self.sim.mempool_feerate_quantiles()
        return {
            "mempool_wu": float(self.sim.w.sum()),
            "mempool_tx": int(self.sim.w.size),
            "arrived_wu": self.last_arrived,
            "ema_arrived_wu": self.ema_arrived,
            "last_util": self.last_util,
            "last_limit_wu": self.limit,
            "fee_median_satvb": fee_med,
            "fee_boundary_satvb": fee_bnd,
            "last_conf_min": self.last_conf,
            "tod": self.sim.step_idx / self.sim.T,
        }

    def _obs(self):
        return make_obs(self._state_dict(), self.base)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "day_index" in options:
            di, ep_seed = options["day_index"], options.get("episode_seed", 0)
        elif self.fixed_seeds is not None:
            di, ep_seed = self.fixed_seeds[self._ep % len(self.fixed_seeds)]
        else:
            di = int(self.rng.integers(len(self.days)))
            ep_seed = int(self.rng.integers(2**31 - 1))
        self._ep += 1
        day = DayProfile.from_row(self.days.iloc[di])
        self.day = day
        self.sim.new_episode(day, ep_seed)
        self.fee_ref = max(day.demand_wu_per_block * day.feerate_sat_vb / 4 / 1e8, 1e-3)
        self.limit = self.base
        self.last_util = 1.0
        self.last_conf = 10.0
        self.last_arrived = day.demand_wu_per_block
        self.ema_arrived = day.demand_wu_per_block
        self.history = []
        return self._obs(), {"day_index": di, "episode_seed": ep_seed}

    def step(self, action):
        a = float(np.asarray(action).reshape(-1)[0])
        new_limit = action_to_limit(a, self.base)
        prev = self.limit
        res = self.sim.step(new_limit)
        reward = compute_reward(res, prev, self.base, self.fee_ref, self.rw,
                                self.sim_cfg["subsidy_btc"])
        self.limit = res.limit_wu
        self.last_util = res.utilization
        self.last_conf = res.mean_conf_min if res.n_tx else self.last_conf
        self.last_arrived = res.arrived_wu
        self.ema_arrived = 0.8 * self.ema_arrived + 0.2 * res.arrived_wu
        info = dict(res.__dict__)
        info["reward"] = reward
        self.history.append(info)
        terminated = self.sim.done
        return self._obs(), reward, terminated, False, info

    def episode_summary(self) -> dict:
        h = pd.DataFrame(self.history)
        waits = np.concatenate(self.sim.confirmed_waits) if self.sim.confirmed_waits else np.zeros(1)
        pending = self.sim.pending_ages_min()
        all_waits = np.concatenate([waits, pending])  # censored: still-waiting tx count too
        return {
            "episode_reward": h["reward"].sum(),
            "avg_confirmation_min": float(waits.mean()) if waits.size else 0.0,
            "p90_confirmation_min": float(np.percentile(waits, 90)) if waits.size else 0.0,
            "avg_wait_incl_pending_min": float(all_waits.mean()),
            "block_utilization_pct": 100 * h["utilization"].mean(),
            "miner_revenue_btc_per_block": h["expected_revenue_btc"].mean(),
            "fees_btc_per_block": h["fees_btc"].mean(),
            "stale_rate_pct": 100 * h["stale_prob"].mean(),
            "avg_limit_mwu": h["limit_wu"].mean() / 1e6,
            "avg_block_mwu": h["block_wu"].mean() / 1e6,
            "end_backlog_mwu": h["backlog_wu"].iloc[-1] / 1e6,
            "chain_growth_mwu_per_day": h["block_wu"].sum() / 1e6,
            "tx_confirmed": int(h["n_tx"].sum()),
        }


def load_days(cfg: dict, split: str | None = None) -> pd.DataFrame:
    from src.utils import resolve

    path = resolve(cfg["data"]["processed_file"])
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python src/data_download.py")
    df = pd.read_csv(path, parse_dates=["date"])
    if split:
        df = df[df["split"] == split]
    return df.reset_index(drop=True)
