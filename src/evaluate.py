"""Compare every policy on the held-out test days and log the comparison to MLflow.

Policies: static 4M cap, rule-based adaptive limit, LSTM forecast baseline, every RL model
in models/ (rl_*.zip). All face identical demand (same day + seed per episode).

Usage:
    python src/evaluate.py --config configs/config.yaml
    python src/evaluate.py --episodes 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.env import BlockWeightEnv, load_days  # noqa: E402
from src.policies import load_all_policies, run_episode  # noqa: E402
from src.utils import ROOT, load_config, resolve, setup_mlflow  # noqa: E402

KEY_METRICS = [
    ("avg_confirmation_min", "Avg confirmation time (min)", "lower"),
    ("avg_wait_incl_pending_min", "Avg wait incl. still-pending tx (min)", "lower"),
    ("block_utilization_pct", "Block utilization (%)", "higher"),
    ("miner_revenue_btc_per_block", "Expected miner revenue (BTC/block)", "higher"),
    ("avg_limit_mwu", "Average limit (M WU)", "info"),
    ("stale_rate_pct", "Stale-block risk (%)", "lower"),
    ("end_backlog_mwu", "Backlog at end of day (M WU)", "lower"),
    ("episode_reward", "Episode reward", "higher"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--episodes", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    n_ep = args.episodes or cfg["evaluation"]["episodes"]

    test_days = load_days(cfg, "test")
    env = BlockWeightEnv(test_days, cfg)
    rng = np.random.default_rng(cfg["seed"])
    plan = [(int(rng.integers(len(test_days))), int(rng.integers(2**31 - 1))) for _ in range(n_ep)]
    policies = load_all_policies(cfg, ROOT / "models")
    print("Policies:", [p.name for p in policies])

    rows, traces = [], {}
    for pol in policies:
        for ep, (di, seed) in enumerate(plan):
            summ, hist = run_episode(env, pol, di, seed)
            rows.append({"policy": pol.name, "episode": ep, **summ})
            if ep == 0:
                traces[pol.name] = pd.DataFrame(hist)
        print(f"  evaluated {pol.name}")

    per_ep = pd.DataFrame(rows)
    table = per_ep.groupby("policy").mean(numeric_only=True).drop(columns="episode")
    table = table.loc[[p.name for p in policies]]
    out_csv = resolve(cfg["evaluation"]["results_csv"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv)
    per_ep.to_csv(out_csv.with_name("eval_per_episode.csv"), index=False)
    # markdown version for README / report
    md = table[[k for k, _, _ in KEY_METRICS]].round(3)
    md.columns = [t for _, t, _ in KEY_METRICS]
    with open(out_csv.with_suffix(".md"), "w", encoding="utf-8") as f:
        f.write(md.to_markdown())
    pd.set_option("display.width", 200)
    print("\n", table[[k for k, _, _ in KEY_METRICS]].round(3))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    art = out_csv.parent
    fig, axes = plt.subplots(2, 4, figsize=(18, 7))
    for ax, (k, title, better) in zip(axes.flat, KEY_METRICS):
        means = per_ep.groupby("policy")[k].mean().loc[table.index]
        sems = per_ep.groupby("policy")[k].sem().loc[table.index]
        ax.bar(range(len(means)), means.values, yerr=sems.values, color="#4C72B0", capsize=3)
        ax.set_xticks(range(len(means)))
        ax.set_xticklabels(means.index, rotation=35, ha="right", fontsize=8)
        ax.set_title(f"{title}" + ("" if better == "info" else f"  ({better} is better)"), fontsize=9)
    fig.suptitle(f"Policy comparison on {n_ep} held-out test days (mean ± s.e.)")
    fig.tight_layout()
    fig.savefig(art / "policy_comparison.png", dpi=120)

    fig2, ax2 = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    first = next(iter(traces.values()))
    ax2[0].plot(first["arrived_wu"] / 1e6, color="grey", lw=1, label="arriving demand")
    for name, h in traces.items():
        ax2[0].plot(h["limit_wu"] / 1e6, lw=1.5, label=name)
        ax2[1].plot(h["backlog_wu"] / 1e6, lw=1.5, label=name)
    ax2[0].set_ylabel("M WU per block"); ax2[0].set_title("Weight limit chosen by each policy (test day 1)")
    ax2[1].set_ylabel("mempool backlog (M WU)"); ax2[1].set_xlabel("block")
    ax2[0].legend(fontsize=7, ncol=3); fig2.tight_layout()
    fig2.savefig(art / "limit_trace.png", dpi=120)

    mlflow = setup_mlflow(cfg, cfg["evaluation"]["experiment_name"])
    with mlflow.start_run(run_name=f"compare_{len(policies)}_policies_{n_ep}eps"):
        mlflow.log_params({"episodes": n_ep, "policies": ",".join(table.index)})
        for name, r in table.iterrows():
            mlflow.log_metrics({f"{name}/{k}": float(r[k]) for k, _, _ in KEY_METRICS})
        for f in ["policy_comparison.png", "limit_trace.png", out_csv.name, "eval_per_episode.csv", out_csv.with_suffix(".md").name]:
            mlflow.log_artifact(str(art / f))
    print(f"\nSaved {out_csv.relative_to(ROOT)} and plots in artifacts/")


if __name__ == "__main__":
    main()
