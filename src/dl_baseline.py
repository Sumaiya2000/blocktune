"""Train the deep-learning baseline: an LSTM that forecasts next-block demand.

Usage:
    python src/dl_baseline.py --config configs/config.yaml
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from src.utils import ROOT, load_config, set_seed, setup_mlflow  # noqa: E402


class LSTMForecaster(nn.Module):
    def __init__(self, n_features: int, hidden_size: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def collect_sequences(cfg, split: str, n_episodes: int, seed: int):
    """Roll out a slowly drifting random limit so the LSTM sees varied states.

    Target = average WU arriving per block over the next `horizon` blocks (/4M).
    Single block arrivals are very noisy because block intervals are exponential,
    so a one-hour horizon gives a forecast that is actually useful for provisioning."""
    from src.env import BlockWeightEnv, load_days

    days = load_days(cfg, split)
    env = BlockWeightEnv(days, cfg, seed=seed)
    rng = np.random.default_rng(seed)
    W, H = cfg["dl_baseline"]["window"], cfg["dl_baseline"]["horizon"]
    X, y = [], []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        a = rng.uniform(-0.3, 0.5)
        obs_list, arrived = [obs], []
        done = False
        while not done:
            a = float(np.clip(a + rng.normal(0, 0.08), -1, 1))
            obs, _, done, _, info = env.step([a])
            obs_list.append(obs)
            arrived.append(info["arrived_wu"] / env.base)
        # obs_list[t] is the state before block t; arrived[t] is demand during block t
        for t in range(W - 1, len(arrived) - H + 1):
            X.append(np.array(obs_list[t - W + 1:t + 1]))
            y.append(float(np.mean(arrived[t:t + H])))
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = cfg["dl_baseline"]
    if args.epochs:
        d["epochs"] = args.epochs
    set_seed(cfg["seed"])

    print("Collecting training sequences from the simulator ...")
    X, y = collect_sequences(cfg, "train", d["train_episodes"], cfg["seed"])
    Xte, yte = collect_sequences(cfg, "test", max(20, d["train_episodes"] // 5), cfg["seed"] + 1)
    n_val = int(0.15 * len(X))
    idx = np.random.permutation(len(X))
    va, tr = idx[:n_val], idx[n_val:]
    print(f"train={len(tr)} val={len(va)} test={len(Xte)} sequences, window={d['window']}")

    model = LSTMForecaster(X.shape[2], d["hidden_size"])
    opt = torch.optim.Adam(model.parameters(), lr=d["learning_rate"])
    loss_fn = nn.MSELoss()
    Xt, yt = torch.tensor(X), torch.tensor(y)

    mlflow = setup_mlflow(cfg, d["experiment_name"])
    with mlflow.start_run(run_name=f"lstm_h{d['hidden_size']}_w{d['window']}"):
        mlflow.log_params({f"lstm_{k}": v for k, v in d.items() if k != "experiment_name"})
        mlflow.log_params({"n_train_seq": len(tr), "n_val_seq": len(va), "n_test_seq": len(Xte)})
        hist = {"train": [], "val": []}
        for ep in range(d["epochs"]):
            model.train()
            perm = tr[np.random.permutation(len(tr))]
            tot = 0.0
            for i in range(0, len(perm), d["batch_size"]):
                b = perm[i:i + d["batch_size"]]
                opt.zero_grad()
                loss = loss_fn(model(Xt[b]), yt[b])
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            model.eval()
            with torch.no_grad():
                vl = loss_fn(model(Xt[va]), yt[va]).item()
            hist["train"].append(tot / len(tr))
            hist["val"].append(vl)
            mlflow.log_metrics({"train_mse": hist["train"][-1], "val_mse": vl}, step=ep)
            print(f"epoch {ep + 1:02d}  train_mse={hist['train'][-1]:.4f}  val_mse={vl:.4f}")

        with torch.no_grad():
            pred = model(torch.tensor(Xte)).numpy()
        base = cfg["simulator"]["base_limit_wu"]
        mae_mwu = float(np.abs(pred - yte).mean() * base / 1e6)
        rmse_mwu = float(np.sqrt(((pred - yte) ** 2).mean()) * base / 1e6)
        naive = float(np.abs(Xte[:, -1, 3] - yte).mean() * base / 1e6)  # EMA arrivals as forecast
        r2 = float(1 - ((pred - yte) ** 2).sum() / ((yte - yte.mean()) ** 2).sum())
        mlflow.log_metrics({"test_mae_mwu": mae_mwu, "test_rmse_mwu": rmse_mwu,
                            "test_r2": r2, "naive_ema_mae_mwu": naive})
        print(f"TEST  MAE={mae_mwu:.3f} MWU  RMSE={rmse_mwu:.3f} MWU  R2={r2:.3f}  (naive EMA MAE={naive:.3f})")

        out = ROOT / "models" / "lstm_forecaster.pt"
        out.parent.mkdir(exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "n_features": X.shape[2],
                    "hidden_size": d["hidden_size"], "window": d["window"]}, out)
        mlflow.log_artifact(str(out), artifact_path="model")

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        with tempfile.TemporaryDirectory() as tmp:
            fig, ax = plt.subplots(1, 2, figsize=(11, 4))
            ax[0].plot(hist["train"], label="train")
            ax[0].plot(hist["val"], label="validation")
            ax[0].set_xlabel("epoch"); ax[0].set_ylabel("MSE"); ax[0].legend(); ax[0].set_title("LSTM loss")
            n = min(300, len(yte))
            ax[1].plot(yte[:n] * base / 1e6, label="actual", lw=1)
            ax[1].plot(pred[:n] * base / 1e6, label="LSTM forecast", lw=1)
            ax[1].set_xlabel("block"); ax[1].set_ylabel("arriving demand (MWU)"); ax[1].legend()
            ax[1].set_title("Test-set forecast")
            fig.tight_layout()
            p = Path(tmp) / "lstm_training.png"
            fig.savefig(p, dpi=120)
            mlflow.log_artifact(str(p), artifact_path="plots")
            fig.savefig(ROOT / "artifacts" / "lstm_training.png", dpi=120)
        print(f"Saved model -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
