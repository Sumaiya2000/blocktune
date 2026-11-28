"""Download Bitcoin network statistics from blockchain.com into data/.

Usage:
    python src/data_download.py                 # download real data (needs internet)
    python src/data_download.py --timespan 2years
    python src/data_download.py --synthetic     # offline fallback, clearly labelled

Output:
    data/raw/<chart>.json                       # untouched API responses
    data/processed/network_daily.csv            # one row per day, merged + derived columns
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import load_config, resolve  # noqa: E402

ESSENTIAL = ["n_transactions", "avg_block_size", "transaction_fees"]


def fetch_chart(url_tpl: str, chart: str, timespan: str, retries: int = 3) -> dict:
    url = url_tpl.format(chart=chart)
    params = {"timespan": timespan, "format": "json", "sampled": "true"}
    headers = {"User-Agent": "BlockTune-student-project/1.0"}
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # network errors, HTTP errors, bad JSON
            last_err = e
            print(f"  [{chart}] attempt {attempt} failed: {e}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"Could not download chart '{chart}': {last_err}")


def chart_to_daily(payload: dict, name: str) -> pd.Series:
    values = payload.get("values", [])
    df = pd.DataFrame(values)
    if df.empty:
        return pd.Series(name=name, dtype=float)
    df["date"] = pd.to_datetime(df["x"], unit="s").dt.normalize()
    s = df.groupby("date")["y"].mean()
    s.name = name
    return s


def add_derived_columns(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Turn raw daily stats into the per-block quantities the simulator needs."""
    sim = cfg["simulator"]
    wpb = sim["weight_per_byte"]
    df = df.sort_index().copy()
    df = df.ffill().bfill()

    tx_per_block = df.get("n_transactions_per_block", df["n_transactions"] / 144.0)
    bytes_per_tx = (df["avg_block_size"] * 1e6) / tx_per_block.clip(lower=1)
    df["weight_per_tx"] = (bytes_per_tx * wpb).clip(400, 8000)

    # Confirmed tx are capped by block space, so add the growth of the mempool back
    # in to approximate the real demand that arrived that day.
    if "mempool_count" in df:
        backlog_growth = df["mempool_count"].diff().clip(lower=0).fillna(0)
    else:
        backlog_growth = 0.0
    df["demand_tx_per_block"] = (df["n_transactions"] + backlog_growth) / 144.0
    df["demand_wu_per_block"] = df["demand_tx_per_block"] * df["weight_per_tx"]

    fee_per_tx_sat = df["transaction_fees"] * 1e8 / df["n_transactions"].clip(lower=1)
    vbytes_per_tx = df["weight_per_tx"] / 4.0
    df["feerate_sat_vb"] = (fee_per_tx_sat / vbytes_per_tx).clip(0.5, 2000)

    if "mempool_size" in df:
        df["mempool_wu"] = df["mempool_size"] * wpb
    else:
        df["mempool_wu"] = 0.0

    n_test = int(len(df) * cfg["data"]["test_fraction"])
    df["split"] = "train"
    df.iloc[len(df) - n_test:, df.columns.get_loc("split")] = "test"
    return df


def make_synthetic(days: int = 1095, seed: int = 0) -> pd.DataFrame:
    """Offline fallback with roughly 2023-2026-like magnitudes. Not real data."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days, freq="D")
    t = np.arange(days)
    weekly = 1 + 0.06 * np.sin(2 * np.pi * t / 7)
    trend = 1 + 0.15 * np.sin(2 * np.pi * t / 365)
    n_tx = 520_000 * weekly * trend * rng.lognormal(0, 0.08, days)
    df = pd.DataFrame(index=dates)
    df["n_transactions"] = n_tx
    df["n_transactions_per_block"] = n_tx / 144
    df["avg_block_size"] = np.clip(1.6 * rng.lognormal(0, 0.05, days), 1.0, 2.2)
    df["mempool_count"] = np.abs(60_000 * rng.lognormal(0, 0.6, days))
    df["mempool_size"] = df["mempool_count"] * 450
    df["transaction_fees"] = np.abs(25 * trend * rng.lognormal(0, 0.5, days))
    df["miners_revenue"] = 3.125 * 144 * 60_000 + df["transaction_fees"] * 60_000
    df["avg_confirmation_time"] = np.abs(12 * rng.lognormal(0, 0.4, days))
    df["difficulty"] = np.linspace(5e13, 1.2e14, days)
    df["hash_rate"] = np.linspace(4e8, 9e8, days)
    df.index.name = "date"
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--timespan", default=None, help="e.g. 1year, 2years, 3years")
    ap.add_argument("--synthetic", action="store_true", help="generate offline synthetic data instead")
    args = ap.parse_args()

    cfg = load_config(args.config)
    raw_dir = resolve(cfg["data"]["raw_dir"])
    out_file = resolve(cfg["data"]["processed_file"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        print("Generating SYNTHETIC data (offline mode) ...")
        df = make_synthetic(seed=cfg["seed"])
        df["source"] = "synthetic"
    else:
        timespan = args.timespan or cfg["data"]["timespan"]
        series = []
        for chart in cfg["data"]["charts"]:
            print(f"Downloading {chart} ({timespan}) ...")
            try:
                payload = fetch_chart(cfg["data"]["api_url"], chart, timespan)
            except RuntimeError as e:
                if chart.replace("-", "_") in ESSENTIAL:
                    print(f"\nERROR: {e}\nCheck your internet connection, or run with --synthetic.")
                    sys.exit(1)
                print(f"  skipping optional chart {chart}")
                continue
            with open(raw_dir / f"{chart}.json", "w", encoding="utf-8") as f:
                json.dump(payload, f)
            series.append(chart_to_daily(payload, chart.replace("-", "_")))
            time.sleep(0.5)  # be polite to the public API
        df = pd.concat(series, axis=1)
        df.index.name = "date"
        df = df.dropna(subset=[c for c in ESSENTIAL if c in df.columns])
        df["source"] = "blockchain.com"

    df = add_derived_columns(df, cfg)
    df.to_csv(out_file)
    print(f"\nSaved {len(df)} days -> {out_file.relative_to(resolve('.'))}")
    print(df[["demand_wu_per_block", "weight_per_tx", "feerate_sat_vb", "split"]].describe(include="all").T)


if __name__ == "__main__":
    main()
