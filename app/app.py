"""BlockTune Streamlit app.

Run locally:  streamlit run app/app.py
Run in Docker: docker run -p 8501:8501 blocktune-app:1.0
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.env import BlockWeightEnv  # noqa: E402
from src.policies import load_all_policies, run_episode  # noqa: E402
from src.predict import REQUIRED, predict_frame, row_to_state  # noqa: E402
from src.utils import load_config  # noqa: E402

st.set_page_config(page_title="BlockTune", layout="wide")


@st.cache_resource
def get_cfg_and_policies():
    cfg = load_config()
    return cfg, load_all_policies(cfg, ROOT / "models")


cfg, policies = get_cfg_and_policies()
names = [p.name for p in policies]

st.title("BlockTune: adaptive Bitcoin block weight limits")
st.caption(
    "Enter or upload a Bitcoin network state and compare the block weight limit recommended by "
    "the static 4M WU cap, a rule-based adaptive limit, an LSTM forecasting baseline and the "
    "reinforcement learning agents trained in a simulated blockchain."
)
st.sidebar.header("Loaded policies")
for n in names:
    st.sidebar.write("•", n)
if not any(n.startswith("rl_") for n in names):
    st.sidebar.warning("No RL model found in models/. Run `python src/train.py` first.")

tab1, tab2, tab3, tab4 = st.tabs(["Single state", "Upload CSV", "Simulate a day", "Evaluation results"])

# ---------------------------------------------------------------- tab 1
with tab1:
    st.subheader("Describe the current network state")
    c1, c2, c3 = st.columns(3)
    with c1:
        mempool_vmb = st.number_input("Mempool size (vMB)", 0.0, 500.0, 45.0, 1.0)
        mempool_tx = st.number_input("Unconfirmed transactions", 0, 1_000_000, 110_000, 1000)
        tps = st.number_input("Incoming transactions per second", 0.0, 60.0, 12.0, 0.5)
    with c2:
        med_fee = st.number_input("Median mempool fee rate (sat/vB)", 0.0, 1000.0, 8.0, 0.5)
        next_fee = st.number_input("Next-block fee rate (sat/vB)", 0.0, 2000.0, 20.0, 0.5)
        util = st.slider("Last block utilization (%)", 0.0, 100.0, 99.5, 0.5)
    with c3:
        cur_limit = st.number_input("Current limit (M WU)", 1.0, 16.0, 4.0, 0.5)
        conf = st.number_input("Avg confirmation time of last block (min)", 0.0, 1440.0, 60.0, 1.0)
        hour = st.slider("Hour of day (UTC)", 0, 23, 14)
        tx_w = st.number_input("Average transaction weight (WU)", 300, 8000, 1100, 50)

    row = dict(mempool_vmb=mempool_vmb, mempool_tx=mempool_tx, incoming_tx_per_s=tps,
               median_fee_sat_vb=med_fee, next_block_fee_sat_vb=next_fee,
               last_block_utilization_pct=util, current_limit_mwu=cur_limit,
               avg_confirmation_min=conf, hour_utc=hour, avg_tx_weight_wu=tx_w)
    if st.button("Recommend limits", type="primary"):
        s = row_to_state(row)
        res = []
        for p in policies:
            p.reset()
            res.append({"policy": p.name, "recommended_limit_MWU": round(p.recommend(s) / 1e6, 3)})
        res = pd.DataFrame(res)
        backlog_blocks = s["mempool_wu"] / cfg["simulator"]["base_limit_wu"]
        demand_blocks = s["arrived_wu"] / cfg["simulator"]["base_limit_wu"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Backlog (blocks of 4M WU)", f"{backlog_blocks:.1f}")
        m2.metric("Incoming demand (× 4M WU/block)", f"{demand_blocks:.2f}")
        m3.metric("Static cap (M WU)", "4.00")
        st.dataframe(res, hide_index=True, use_container_width=True)
        st.bar_chart(res.set_index("policy"), y="recommended_limit_MWU")
        st.caption("LSTM sees only this single state here (repeated as its history window). "
                   "Upload a CSV of consecutive states to give it a real history.")

# ---------------------------------------------------------------- tab 2
with tab2:
    st.subheader("Upload consecutive network states (CSV)")
    st.write("Required columns:", ", ".join(f"`{c}`" for c in REQUIRED), "(optional `avg_tx_weight_wu`).")
    sample = ROOT / "samples" / "sample_network_states.csv"
    if sample.exists():
        st.download_button("Download sample CSV", sample.read_bytes(), "sample_network_states.csv", "text/csv")
    up = st.file_uploader("CSV or Excel file", type=["csv", "xlsx"])
    use_sample = st.checkbox("Use the bundled sample file instead", value=up is None)
    df = None
    if up is not None:
        df = pd.read_excel(up) if up.name.endswith(".xlsx") else pd.read_csv(up)
    elif use_sample and sample.exists():
        df = pd.read_csv(sample)
    if df is not None:
        try:
            out = predict_frame(df, cfg, policies)
        except ValueError as e:
            st.error(str(e))
        else:
            rec_cols = [f"{n}_mwu" for n in names]
            st.line_chart(out[rec_cols].rename(columns=lambda c: c[:-4]))
            st.dataframe(out, use_container_width=True)
            st.download_button("Download predictions", out.to_csv(index=False).encode(),
                               "blocktune_predictions.csv", "text/csv")

# ---------------------------------------------------------------- tab 3
with tab3:
    st.subheader("Run every policy through the same simulated day")
    c1, c2, c3 = st.columns(3)
    demand = c1.slider("Average demand (× 4M WU per block)", 0.5, 2.0, 1.05, 0.05)
    fee = c2.slider("Average fee rate (sat/vB)", 1.0, 100.0, 10.0, 1.0)
    seed = c3.number_input("Random seed", 0, 10_000, 7)
    surge = st.checkbox("Allow demand surges (e.g. inscription waves)", value=True)
    chosen = st.multiselect("Policies", names, default=names)
    if st.button("Simulate 144 blocks", type="primary"):
        sim_cfg = {**cfg, "simulator": {**cfg["simulator"], "surge_prob": cfg["simulator"]["surge_prob"] if surge else 0.0}}
        day = pd.DataFrame([{"demand_wu_per_block": demand * 4e6, "weight_per_tx": 1100.0,
                             "feerate_sat_vb": fee, "mempool_wu": 20e6}])
        env = BlockWeightEnv(day, sim_cfg)
        summaries, limits, backlog = [], {}, {}
        with st.spinner("Simulating ..."):
            for p in policies:
                if p.name not in chosen:
                    continue
                summ, hist = run_episode(env, p, 0, int(seed))
                h = pd.DataFrame(hist)
                summaries.append({"policy": p.name, **summ})
                limits[p.name] = h["limit_wu"] / 1e6
                backlog[p.name] = h["backlog_wu"] / 1e6
                limits["demand (6-block avg)"] = h["arrived_wu"].rolling(6, min_periods=1).mean() / 1e6
        st.write("**Limit per block (M WU)**")
        st.line_chart(pd.DataFrame(limits))
        st.write("**Mempool backlog (M WU)**")
        st.line_chart(pd.DataFrame(backlog))
        cols = ["policy", "avg_confirmation_min", "avg_wait_incl_pending_min", "block_utilization_pct",
                "miner_revenue_btc_per_block", "avg_limit_mwu", "stale_rate_pct", "end_backlog_mwu", "episode_reward"]
        st.dataframe(pd.DataFrame(summaries)[cols].round(3), hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- tab 4
with tab4:
    st.subheader("Held-out test results (from `python src/evaluate.py`)")
    res_csv = ROOT / "artifacts" / "eval_results.csv"
    if res_csv.exists():
        st.dataframe(pd.read_csv(res_csv).round(3), hide_index=True, use_container_width=True)
        for img in ["policy_comparison.png", "limit_trace.png", "lstm_training.png"]:
            p = ROOT / "artifacts" / img
            if p.exists():
                st.image(str(p), caption=img)
    else:
        st.info("No evaluation results yet. Run `python src/evaluate.py`.")
