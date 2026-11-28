"""Prediction pipeline: network state(s) -> recommended block weight limit from every policy.

Input CSV columns (one row per observed network state, oldest first):
    mempool_vmb               virtual MB waiting in the mempool (as shown on mempool.space)
    mempool_tx                number of unconfirmed transactions
    incoming_tx_per_s         new transactions per second
    median_fee_sat_vb         median fee rate in the mempool (sat/vB)
    next_block_fee_sat_vb     fee rate needed to get into the next 4M WU block (sat/vB)
    last_block_utilization_pct
    current_limit_mwu         limit used for the last block (4.0 today)
    avg_confirmation_min      average confirmation time of the last block
    hour_utc                  0-23
    avg_tx_weight_wu          (optional, default 1100)

Usage:
    python src/predict.py --input samples/sample_network_states.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.policies import load_all_policies  # noqa: E402
from src.utils import ROOT, load_config  # noqa: E402

REQUIRED = ["mempool_vmb", "mempool_tx", "incoming_tx_per_s", "median_fee_sat_vb",
            "next_block_fee_sat_vb", "last_block_utilization_pct", "current_limit_mwu",
            "avg_confirmation_min", "hour_utc"]


def row_to_state(r: dict, ema_arrived: float | None = None) -> dict:
    tx_w = float(r.get("avg_tx_weight_wu", 1100) or 1100)
    arrived = float(r["incoming_tx_per_s"]) * 600 * tx_w
    return {
        "mempool_wu": float(r["mempool_vmb"]) * 4e6,
        "mempool_tx": float(r["mempool_tx"]),
        "arrived_wu": arrived,
        "ema_arrived_wu": arrived if ema_arrived is None else ema_arrived,
        "last_util": float(r["last_block_utilization_pct"]) / 100.0,
        "last_limit_wu": float(r["current_limit_mwu"]) * 1e6,
        "fee_median_satvb": float(r["median_fee_sat_vb"]),
        "fee_boundary_satvb": float(r["next_block_fee_sat_vb"]),
        "last_conf_min": float(r["avg_confirmation_min"]),
        "tod": (float(r["hour_utc"]) % 24) / 24.0,
    }


def validate(df: pd.DataFrame) -> list[str]:
    return [c for c in REQUIRED if c not in df.columns]


def predict_frame(df: pd.DataFrame, cfg: dict, policies=None) -> pd.DataFrame:
    """Rows are treated as consecutive states, so the LSTM gets a real history window."""
    missing = validate(df)
    if missing:
        raise ValueError(f"missing columns: {missing}")
    policies = policies or load_all_policies(cfg, ROOT / "models")
    for p in policies:
        p.reset()
    out, ema = [], None
    for _, r in df.iterrows():
        s = row_to_state(r.to_dict(), ema)
        ema = s["arrived_wu"] if ema is None else 0.8 * ema + 0.2 * s["arrived_wu"]
        s["ema_arrived_wu"] = ema
        rec = {f"{p.name}_mwu": round(p.recommend(s) / 1e6, 3) for p in policies}
        out.append(rec)
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--input", default="samples/sample_network_states.csv")
    ap.add_argument("--output", default="artifacts/predictions.csv")
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = pd.read_csv(ROOT / args.input if not Path(args.input).is_absolute() else args.input)
    res = predict_frame(df, cfg)
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(res[[c for c in res.columns if c.endswith("_mwu")]].to_string())
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
