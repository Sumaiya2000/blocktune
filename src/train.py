"""Train RL agents (SAC / PPO) that set the block weight limit, tracked with MLflow.

Usage:
    python src/train.py --config configs/config.yaml               # all experiments in config
    python src/train.py --only sac_lr3e-4_g0.95                    # one experiment
    python src/train.py --timesteps 5000                           # quick smoke test
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402

from src.env import BlockWeightEnv, load_days  # noqa: E402
from src.policies import RLPolicy, run_episode  # noqa: E402
from src.utils import ROOT, load_config, set_seed, setup_mlflow  # noqa: E402


class MLflowCallback(BaseCallback):
    """Logs every finished episode and a periodic validation score to MLflow."""

    def __init__(self, mlflow, val_env, cfg, eval_every: int, n_eval: int):
        super().__init__()
        self.mlflow, self.val_env, self.cfg = mlflow, val_env, cfg
        self.eval_every, self.n_eval = eval_every, n_eval
        self.ep_rewards, self.val_curve = [], []
        self._ep_r, self._ep_util, self._ep_lim, self._ep_back = 0.0, [], [], []

    def _on_step(self) -> bool:
        info = self.locals["infos"][0]
        self._ep_r += float(self.locals["rewards"][0])
        self._ep_util.append(info["utilization"])
        self._ep_lim.append(info["limit_wu"])
        self._ep_back.append(info["backlog_wu"])
        if self.locals["dones"][0]:
            self.ep_rewards.append(self._ep_r)
            self.mlflow.log_metrics({
                "train/episode_reward": self._ep_r,
                "train/block_utilization_pct": 100 * float(np.mean(self._ep_util)),
                "train/avg_limit_mwu": float(np.mean(self._ep_lim)) / 1e6,
                "train/avg_backlog_mwu": float(np.mean(self._ep_back)) / 1e6,
            }, step=self.num_timesteps)
            self._ep_r, self._ep_util, self._ep_lim, self._ep_back = 0.0, [], [], []
        if self.num_timesteps % self.eval_every == 0:
            score = self.validate()
            self.val_curve.append((self.num_timesteps, score))
            self.mlflow.log_metric("val/episode_reward", score, step=self.num_timesteps)
            print(f"  step {self.num_timesteps}: validation reward {score:.1f}")
        return True

    def validate(self) -> float:
        rewards = []
        for i in range(self.n_eval):
            obs, _ = self.val_env.reset(options={"day_index": i % len(self.val_env.days), "episode_seed": 1000 + i})
            done, R = False, 0.0
            while not done:
                a, _ = self.model.predict(obs, deterministic=True)
                obs, r, done, _, _ = self.val_env.step(a)
                R += r
            rewards.append(R)
        return float(np.mean(rewards))


def build_model(exp: dict, env, seed: int):
    common = dict(learning_rate=exp["learning_rate"], gamma=exp["gamma"], seed=seed, verbose=0,
                  policy_kwargs=dict(net_arch=exp["net_arch"]), device="cpu")
    if exp["algo"] == "sac":
        return SAC("MlpPolicy", env, batch_size=exp["batch_size"], buffer_size=100_000,
                   learning_starts=1000, train_freq=1, **common)
    if exp["algo"] == "ppo":
        return PPO("MlpPolicy", env, batch_size=exp["batch_size"], n_steps=1440, **common)
    raise ValueError(f"unknown algo {exp['algo']}")


def train_one(cfg: dict, exp: dict, timesteps: int):
    set_seed(cfg["seed"])
    tr_days = load_days(cfg, "train")
    # validation = the last 10% of the training period (test split stays untouched)
    n_val = max(5, len(tr_days) // 10)
    fit_days, val_days = tr_days.iloc[:-n_val], tr_days.iloc[-n_val:]
    env = Monitor(BlockWeightEnv(fit_days, cfg, seed=cfg["seed"]))
    val_env = BlockWeightEnv(val_days, cfg, seed=cfg["seed"] + 1)

    mlflow = setup_mlflow(cfg, cfg["training"]["experiment_name"])
    with mlflow.start_run(run_name=exp["name"]):
        mlflow.log_params({**{k: str(v) for k, v in exp.items()}, "total_timesteps": timesteps,
                           "n_fit_days": len(fit_days), "n_val_days": len(val_days)})
        mlflow.log_params({f"reward_{k}": v for k, v in cfg["reward"].items()})
        mlflow.log_params({f"sim_{k}": v for k, v in cfg["simulator"].items()})
        mlflow.set_tags({"model_type": "reinforcement_learning", "algo": exp["algo"]})

        model = build_model(exp, env, cfg["seed"])
        cb = MLflowCallback(mlflow, val_env, cfg, cfg["training"]["eval_every"], cfg["training"]["eval_episodes"])
        t0 = time.time()
        print(f"\n=== Training {exp['name']} ({exp['algo'].upper()}) for {timesteps} steps ===")
        model.learn(total_timesteps=timesteps, callback=cb, progress_bar=False)
        minutes = (time.time() - t0) / 60
        mlflow.log_metric("train_minutes", minutes)

        out = ROOT / "models" / f"rl_{exp['name']}.zip"
        model.save(str(out))
        mlflow.log_artifact(str(out), artifact_path="model")
        mlflow.log_artifact(str(ROOT / "configs" / "config.yaml"), artifact_path="config")

        # final validation metrics with the saved policy
        pol = RLPolicy(cfg, out)
        sums = [run_episode(val_env, pol, i % len(val_days), 2000 + i)[0] for i in range(10)]
        final = {f"final_val/{k}": float(np.mean([s[k] for s in sums])) for k in sums[0]}
        mlflow.log_metrics(final)

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        with tempfile.TemporaryDirectory() as tmp:
            fig, ax = plt.subplots(figsize=(7, 4))
            r = np.array(cb.ep_rewards)
            ax.plot(r, alpha=0.3, label="episode reward")
            if len(r) >= 10:
                ax.plot(np.convolve(r, np.ones(10) / 10, mode="valid"), label="moving avg (10)")
            if cb.val_curve:
                xs = [s / cfg["simulator"]["blocks_per_episode"] for s, _ in cb.val_curve]
                ax.plot(xs, [v for _, v in cb.val_curve], "o-", label="validation")
            ax.set_xlabel("episode (1 simulated day)"); ax.set_ylabel("reward")
            ax.set_title(f"Learning curve: {exp['name']}"); ax.legend()
            fig.tight_layout()
            p = Path(tmp) / f"learning_curve_{exp['name']}.png"
            fig.savefig(p, dpi=120)
            fig.savefig(ROOT / "artifacts" / p.name, dpi=120)
            mlflow.log_artifact(str(p), artifact_path="plots")
        print(f"Done in {minutes:.1f} min. final validation reward = {final['final_val/episode_reward']:.1f}")
        print(f"Saved {out.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--only", default=None, help="name of a single experiment from the config")
    ap.add_argument("--timesteps", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    steps = args.timesteps or cfg["training"]["total_timesteps"]
    exps = cfg["training"]["experiments"]
    if args.only:
        exps = [e for e in exps if e["name"] == args.only]
        if not exps:
            sys.exit(f"No experiment named {args.only} in config")
    for exp in exps:
        train_one(cfg, exp, steps)


if __name__ == "__main__":
    main()
