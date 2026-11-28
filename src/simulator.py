"""Fast, data-driven Bitcoin mempool / block simulator measured in weight units (WU).

Compared with the original thesis simulator (Python Transaction objects, wall-clock
waiting times, a heap per tx) this version:
  * works on numpy arrays, so a 144-block day runs in well under a second,
  * uses simulated time (exponential block intervals, mean 600 s), not time.time_ns(),
  * is calibrated from real daily blockchain.com statistics,
  * pre-generates the demand of an episode from a seed, so every policy
    (RL, static, rule-based, LSTM) faces exactly the same transactions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DayProfile:
    """Demand profile for one simulated day, taken from one row of the processed CSV."""
    demand_wu_per_block: float
    weight_per_tx: float
    feerate_sat_vb: float
    mempool_wu: float = 0.0

    @classmethod
    def from_row(cls, row) -> "DayProfile":
        return cls(
            demand_wu_per_block=float(row["demand_wu_per_block"]),
            weight_per_tx=float(row["weight_per_tx"]),
            feerate_sat_vb=float(row["feerate_sat_vb"]),
            mempool_wu=float(row.get("mempool_wu", 0.0)),
        )


@dataclass
class BlockResult:
    limit_wu: float
    block_wu: float
    n_tx: int
    fees_btc: float
    stale_prob: float
    expected_revenue_btc: float
    utilization: float
    mean_conf_min: float
    arrived_wu: float
    backlog_wu: float
    backlog_tx: int
    interval_s: float


class MempoolSimulator:
    def __init__(self, sim_cfg: dict):
        self.cfg = sim_cfg
        self.base = float(sim_cfg["base_limit_wu"])
        self.T = int(sim_cfg["blocks_per_episode"])
        self.reset_state()

    # ------------------------------------------------------------------ setup
    def reset_state(self):
        # Mempool kept sorted by fee rate (descending) -> mining is a prefix slice.
        self.fee = np.empty(0)      # sat per WU
        self.w = np.empty(0)        # weight of each tx
        self.t_arr = np.empty(0)    # arrival time (s)
        self.now = 0.0
        self.step_idx = 0
        self.confirmed_waits: list[np.ndarray] = []

    def new_episode(self, day: DayProfile, seed: int):
        """Pre-generate all demand for the episode from a seed (policy independent)."""
        c = self.cfg
        rng = np.random.default_rng(seed)
        self.reset_state()
        self.day = day
        self.seed = seed
        T = self.T

        self.intervals = rng.exponential(c["block_interval_s"], T)
        phase = rng.uniform(0, 2 * np.pi)
        t = np.arange(T)
        intraday = 1 + c["intraday_amplitude"] * np.sin(2 * np.pi * t / T + phase)
        surge = np.ones(T)
        i = 0
        while i < T:
            if rng.random() < c["surge_prob"]:
                L = rng.integers(c["surge_length"][0], c["surge_length"][1] + 1)
                surge[i:i + L] *= rng.uniform(*c["surge_multiplier"])
                i += L
            else:
                i += 1
        self.demand_mult = intraday * surge
        # expected tx count per block-interval second
        tx_per_s = day.demand_wu_per_block / day.weight_per_tx / c["block_interval_s"]
        self.lam = tx_per_s * self.demand_mult * self.intervals
        self.step_seeds = rng.integers(0, 2**31 - 1, T)

        # starting backlog (lower-fee leftovers), capped to keep things fast
        init_wu = min(day.mempool_wu, 40 * self.base)
        n0 = int(init_wu / day.weight_per_tx)
        if n0 > 0:
            f, w = self._draw_tx(rng, n0, fee_shift=-0.7)
            ages = rng.uniform(0, 6 * 3600, n0)
            self._insert(f, w, -ages)

    def _draw_tx(self, rng, n: int, fee_shift: float = 0.0):
        d = self.day
        sigma = self.cfg["fee_sigma"]
        # log-normal fee rate whose mean equals the daily average (sat/vB -> sat/WU)
        mu = np.log(max(d.feerate_sat_vb, 0.5) / 4.0) - 0.5 * sigma**2 + fee_shift
        fee = rng.lognormal(mu, sigma, n)
        w = np.clip(rng.lognormal(np.log(d.weight_per_tx) - 0.32, 0.8, n), 300, 400_000)
        return fee, w

    def _insert(self, fee, w, t_arr):
        order = np.argsort(-fee, kind="stable")
        fee, w, t_arr = fee[order], w[order], t_arr[order]
        if self.fee.size == 0:
            self.fee, self.w, self.t_arr = fee, w, t_arr
        else:
            pos = np.searchsorted(-self.fee, -fee, side="right")
            self.fee = np.insert(self.fee, pos, fee)
            self.w = np.insert(self.w, pos, w)
            self.t_arr = np.insert(self.t_arr, pos, t_arr)
        cap = self.cfg["mempool_cap_tx"]
        if self.fee.size > cap:  # evict the cheapest transactions (like Bitcoin Core)
            self.fee, self.w, self.t_arr = self.fee[:cap], self.w[:cap], self.t_arr[:cap]

    # -------------------------------------------------------------- dynamics
    def peek_arrivals(self):
        """Arrivals that will land before the next block (used by step)."""
        rng = np.random.default_rng(int(self.step_seeds[self.step_idx]))
        n = rng.poisson(self.lam[self.step_idx])
        fee, w = self._draw_tx(rng, n)
        t = self.now + rng.uniform(0, self.intervals[self.step_idx], n)
        return fee, w, t

    def step(self, limit_wu: float) -> BlockResult:
        c = self.cfg
        limit_wu = float(np.clip(limit_wu, c["min_limit_wu"], c["max_limit_wu"]))
        fee, w, t = self.peek_arrivals()
        arrived_wu = float(w.sum())
        self._insert(fee, w, t)
        self.now += self.intervals[self.step_idx]

        # Greedy block template: highest fee rate first until the limit is reached.
        k_max = min(self.w.size, int(limit_wu / 300) + 1)
        cum = np.cumsum(self.w[:k_max])
        k = int(np.searchsorted(cum, limit_wu, side="right"))
        block_wu = float(cum[k - 1]) if k > 0 else 0.0
        fees_sat = float((self.fee[:k] * self.w[:k]).sum())
        waits = (self.now - self.t_arr[:k]) / 60.0
        self.confirmed_waits.append(waits)
        self.fee, self.w, self.t_arr = self.fee[k:], self.w[k:], self.t_arr[k:]

        delay = c["propagation_base_s"] + c["propagation_per_mwu_s"] * block_wu / 1e6
        stale = 1 - np.exp(-delay / c["block_interval_s"])
        fees_btc = fees_sat / 1e8
        res = BlockResult(
            limit_wu=limit_wu,
            block_wu=block_wu,
            n_tx=k,
            fees_btc=fees_btc,
            stale_prob=float(stale),
            expected_revenue_btc=(c["subsidy_btc"] + fees_btc) * (1 - stale),
            utilization=block_wu / limit_wu,
            mean_conf_min=float(waits.mean()) if k else 0.0,
            arrived_wu=arrived_wu,
            backlog_wu=float(self.w.sum()),
            backlog_tx=int(self.w.size),
            interval_s=float(self.intervals[self.step_idx]),
        )
        self.step_idx += 1
        return res

    @property
    def done(self) -> bool:
        return self.step_idx >= self.T

    # --------------------------------------------------------------- summary
    def mempool_feerate_quantiles(self):
        """Median fee rate of the mempool and fee rate at the 4M WU boundary (sat/vB)."""
        if self.fee.size == 0:
            return 0.0, 0.0
        med = float(np.median(self.fee)) * 4
        cum = np.cumsum(self.w)
        j = min(int(np.searchsorted(cum, self.base)), self.fee.size - 1)
        return med, float(self.fee[j]) * 4

    def pending_ages_min(self):
        return (self.now - self.t_arr) / 60.0
