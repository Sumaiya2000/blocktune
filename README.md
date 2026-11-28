# BlockTune: Learning Adaptive Bitcoin Block Weight Limits with Reinforcement Learning

SICIP Machine Learning & Deep Learning program, BRAC University · Final project
**Sumaiya** (Trainee ID 1000129288)

BlockTune trains a reinforcement learning agent in a simulated blockchain environment to set Bitcoin's block weight limit from live network conditions, instead of relying on the fixed 4M weight-unit (WU) cap. The agent is compared with the static cap, a rule-based adaptive limit and a deep learning (LSTM) baseline on confirmation time, block utilization and miner revenue. Every experiment is tracked with MLflow, and a Dockerized Streamlit app lets a user enter or upload network states and compare the limits each policy recommends.

---

## 1. Project overview

| | |
|---|---|
| **Domain** | Reinforcement learning for sequential decision making (same family as the "RL for stock market" option: an agent observes a time series and picks an action every step) |
| **Problem** | Bitcoin blocks are capped at 4M WU. When demand rises, the mempool backlog grows and users wait hours. A larger fixed cap wastes space and raises node and propagation costs when demand is low. |
| **Input** | A network state: mempool size and count, incoming transaction rate, fee rates, last block utilization, current limit, confirmation time, hour of day. One state (form) or a CSV/Excel file of consecutive states (upload). |
| **Output** | The recommended block weight limit (M WU) from each policy, plus a side-by-side simulation of a full day (confirmation time, utilization, miner revenue, backlog). |

This project extends our 2023 BSc thesis ("A Scalable Bitcoin Blockchain Network by Dynamic Block Size Adjustment using Reinforcement Learning"), which tuned the legacy 1 MB block *size*. BlockTune updates the idea to today's SegWit rules (4M WU block weight, 3.125 BTC subsidy after the 2024 halving), rewrites the simulator so it is fast and calibrated from real data, adds an LSTM baseline, MLflow tracking and a Dockerized UI.

## 2. Dataset

* **Source:** blockchain.com Bitcoin charts (https://www.blockchain.com/explorer/assets/btc), fetched through the public Charts API `https://api.blockchain.info/charts/<chart>?timespan=3years&format=json`.
* **Charts used (daily):** `n-transactions`, `n-transactions-per-block`, `avg-block-size`, `mempool-count`, `mempool-size`, `transaction-fees`, `miners-revenue`, `avg-confirmation-time`, `difficulty`, `hash-rate`.
* * **Size:** 1,091 days (29 Nov 2023 – 26 Nov 2026), one row per day after merging. The most recent 218 days are the test set. Time series, tabular.
* **Download:** `python src/data_download.py` saves the raw JSON in `data/raw/` and a merged file `data/processed/network_daily.csv`. Nothing in `data/` is committed.
* **Why it fits:** an RL agent cannot be trained on the live Bitcoin network, so it is trained in a simulator. The real data sets the simulator's demand level (tx per block), average transaction weight, fee-rate level and starting backlog for each simulated day. The most recent 20% of days are held out as the test period.

Derived columns (in `src/data_download.py`): `weight_per_tx` (block size × 2.5 WU/byte ÷ tx per block), `demand_wu_per_block` (confirmed tx + mempool growth, × weight), `feerate_sat_vb`, `mempool_wu`, and the `split` column (train/test by date).

> No internet? `python src/data_download.py --synthetic` creates a clearly labelled synthetic dataset so the pipeline can still be tested. All reported results use the real data.

## 3. Setup

Python 3.11 is recommended (3.10–3.12 work).

```bash
git clone https://github.com/Sumaiya2000/blocktune.git
cd blocktune
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate
pip install -r requirements.txt
```

## 4. How to run (from a fresh clone)

| Step | Command | Time (laptop CPU) |
|---|---|---|
| 1. Fetch data | `python src/data_download.py` | < 1 min |
| 2. Explore data | `jupyter notebook notebooks/exploration.ipynb` | optional |
| 3. Train LSTM baseline | `python src/dl_baseline.py --config configs/config.yaml` | ~2 min |
| 4. Train RL agents (3 runs) | `python src/train.py --config configs/config.yaml` | ~15–25 min |
| 5. Open MLflow UI | `python src/mlflow_ui.py` → http://localhost:5000 | |
| 6. Evaluate all policies | `python src/evaluate.py` | ~1 min |
| 7. Predict from a CSV | `python src/predict.py --input samples/sample_network_states.csv` | seconds |
| 8. Run the app locally | `streamlit run app/app.py` → http://localhost:8501 | |

Train one run only: `python src/train.py --only sac_lr3e-4_g0.95`. Quick smoke test: `python src/train.py --timesteps 3000`.

## 5. Method

### 5.1 Simulator and environment (`src/simulator.py`, `src/env.py`)
* One step = one block. Block intervals are exponential (mean 600 s), as in real mining.
* Transactions arrive as a Poisson process whose rate comes from the day's real demand, with a day/night cycle and random demand surges (like inscription waves).
* Fee rates are log-normal around the day's real average; transaction weights are log-normal around the day's real average weight.
* Miners fill each block greedily by fee rate up to the limit. The mempool evicts the cheapest transactions above 200k entries.
* Stale-block risk grows with block weight (propagation delay), so expected miner revenue = (subsidy + fees) × (1 − stale probability).
* All demand in an episode is pre-generated from a seed, so every policy is evaluated on exactly the same transactions.

**Observation (11 values):** backlog (log), mempool tx count (log), arrivals in the last block, smoothed arrivals, last utilization, current limit, median mempool fee rate, fee rate at the 4M boundary, last confirmation time, time of day (sin, cos).

**Action:** a ∈ [−1, 1] mapped to a limit of 4M × 2^(2a), i.e. 1M to 16M WU on a log scale.

**Reward:** `0.5·revenue gain + 1.0·utilization − 1.0·backlog − 0.5·(limit/4M − 1)²₊ − 0.2·|Δlimit|/4M`. The size term stands for the node, bandwidth and decentralization cost that motivates a cap in the first place. Weights are in `configs/config.yaml`.

### 5.2 Policies compared
| Policy | File | Idea |
|---|---|---|
| `static_4M` | `src/policies.py` | Today's fixed consensus cap |
| `rule_adaptive` | `src/policies.py` | +10% when blocks are full and a backlog exists, −5% when utilization < 60% (in the spirit of BCH's ABLA and Monero's median rule) |
| `lstm_forecast` | `src/dl_baseline.py` | LSTM (64 units) forecasts demand over the next 6 blocks from the last 12 observations; limit = forecast × 1.05 + 10% of the backlog |
| `rl_sac_*`, `rl_ppo_*` | `src/train.py` | Stable-Baselines3 SAC and PPO agents |

## 6. MLflow experiment tracking

Runs are stored in the committed `mlruns/` folder. Start the UI with `python src/mlflow_ui.py` (it sets `MLFLOW_ALLOW_FILE_STORE=true`, which newer MLflow versions need for a folder-based store).

| Experiment | Runs | Logged |
|---|---|---|
| `BlockTune-RL-training` | `sac_lr3e-4_g0.95`, `sac_lr1e-3_g0.99`, `ppo_lr3e-4_g0.95` | params (algo, learning rate, gamma, batch size, network size, reward weights, simulator settings), per-episode reward/utilization/limit/backlog, validation reward every 5k steps, final validation metrics, model zip, config, learning-curve plot |
| `BlockTune-LSTM-baseline` | `lstm_h64_w12` | params, train/val MSE per epoch, test MAE/RMSE/R² (and a naive EMA forecast for reference), model weights, loss and forecast plots |
| `BlockTune-evaluation` | `compare_6_policies_30eps` | every metric for every policy, comparison plots, CSV/markdown tables |

![MLflow runs](screenshots/mlflow_runs.png)
![MLflow run detail](screenshots/mlflow_run_detail.png)

## 7. Evaluation

`python src/evaluate.py` runs every policy on 30 held-out test days (same demand for all) and writes `artifacts/eval_results.csv`, `artifacts/eval_results.md` and two plots.

| policy              |   Avg confirmation time (min) |   Avg wait incl. still-pending tx (min) |   Block utilization (%) |   Expected miner revenue (BTC/block) |   Average limit (M WU) |   Stale-block risk (%) |   Backlog at end of day (M WU) |   Episode reward |
|:--------------------|------------------------------:|----------------------------------------:|------------------------:|-------------------------------------:|-----------------------:|-----------------------:|-------------------------------:|-----------------:|
| static_4M           |                        88.568 |                                 185.978 |                  99.156 |                                3.139 |                  4     |                  0.413 |                        141.043 |         -311.187 |
| rule_adaptive       |                        34.714 |                                  34.9   |                  65.981 |                                3.136 |                  8.838 |                  0.562 |                          5.456 |          -90.905 |
| lstm_forecast       |                        35.147 |                                  35.614 |                  81.576 |                                3.136 |                  6.686 |                  0.56  |                          9.091 |           22.594 |
| rl_ppo_lr3e-4_g0.95 |                        56.873 |                                 331.014 |                  99.735 |                                3.137 |                  1.369 |                  0.197 |                        179.097 |         -366.262 |
| rl_sac_lr1e-3_g0.99 |                        44.886 |                                  45.933 |                  94.108 |                                3.136 |                  5.854 |                  0.552 |                         20.227 |           -6.556 |
| rl_sac_lr3e-4_g0.95 |                        39.763 |                                  41.734 |                  90.14  |                                3.136 |                  5.93  |                  0.544 |                         25.164 |           11.85  |

![Policy comparison](artifacts/policy_comparison.png)
![Limit trace](artifacts/limit_trace.png)

**How to read it:** lower confirmation time and backlog are better for users; higher utilization means less wasted block space; the average limit and stale risk show the cost side. The episode reward combines these with the weights above.

**Interpretation.** The static 4M WU cap keeps blocks almost completely full (99.2%), but it cannot keep up with demand surges. By the end of a test day it leaves about 141M WU of transactions waiting, and once still-pending transactions are counted the average wait is 186 minutes. Every adaptive policy except PPO avoided most of this backlog.

The best RL agent, SAC with learning rate 3e-4 and gamma 0.95, cut the average confirmation time from 88.6 to 39.8 minutes (55% lower) and the end-of-day backlog from 141M to 25M WU. It did this with a fairly small average limit of 5.9M WU, and blocks stayed 90% full. The LSTM forecast baseline had the highest overall reward (22.6 against 11.9 for SAC). It cleared the backlog slightly faster (35.1 minutes) but used larger blocks (6.7M WU on average) that were less full (81.6%). The rule-based limit had the lowest confirmation time (34.7 minutes), but it grew the limit to 8.8M WU while blocks were only 66% full. The size penalty in the reward pulled its score down to -90.9 for that reason.

The PPO agent did not learn a useful policy in 30,000 steps. It shrank the limit to about 1.4M WU, so the backlog grew to 179M WU and the wait including pending transactions reached 331 minutes. Its 56.9-minute confirmation time looks reasonable only because many transactions were never confirmed. PPO learns only from its most recent experience, while SAC reuses past experience from a replay buffer, so PPO probably needs much longer training here.

Expected miner revenue was almost the same for all policies (3.136–3.139 BTC per block). The 3.125 BTC subsidy dominates, and fees and stale-block risk (0.2–0.6%) change it very little. In short, a learned or forecast-based limit can remove most of the waiting caused by a fixed cap. In this simulator the SAC agent used the least extra block space to get there, but it did not beat the LSTM baseline on the combined reward.

## 8. Course techniques used

| Technique | Where |
|---|---|
| Data fetching and preprocessing (API download, daily resampling, merge, forward-fill, derived features, time-based train/test split) | `src/data_download.py` |
| Exploratory data analysis | `notebooks/exploration.ipynb` |
| Reinforcement learning (SAC, PPO) in a custom Gymnasium environment | `src/env.py`, `src/simulator.py`, `src/train.py` |
| Deep learning: LSTM sequence model (PyTorch), MSE loss, Adam | `src/dl_baseline.py` |
| Hyperparameter comparison (learning rate, gamma, network size, algorithm) | `configs/config.yaml` → `training.experiments` |
| MLflow experiment tracking (params, metrics, artifacts, plots) | `src/train.py`, `src/dl_baseline.py`, `src/evaluate.py`, `mlruns/` |
| Model evaluation on held-out data against baselines | `src/evaluate.py` |
| Prediction pipeline | `src/predict.py` |
| UI serving with Streamlit | `app/app.py` |
| Dockerization | `Dockerfile`, `requirements-app.txt` |
| Reproducible structure, config file, seeds | `configs/config.yaml`, `src/utils.py` |

## 9. Docker prediction app

```bash
docker build -t blocktune-app:1.0 .
docker run -p 8501:8501 blocktune-app:1.0
```
Open http://localhost:8501.

* **Single state:** type a network state and press *Recommend limits*.
* **Upload CSV:** upload a CSV/Excel file of consecutive states (`samples/sample_network_states.csv` is a ready example, also downloadable in the app). Each row gets a recommendation from every policy; download the results as CSV.
* **Simulate a day:** pick a demand level, fee level and seed; every policy runs through the same 144 blocks.
* **Evaluation results:** the held-out test table and plots.

The image contains the trained models from `models/` (all under 5 MB), so it works right after cloning.

![Docker running](screenshots/docker_app_running.png)
![Demo output](screenshots/demo_output.png)
![CSV upload](screenshots/demo_upload.png)

## 10. Repository structure

```
blocktune/
├── README.md, final_report.md, SICIP_Sumaiya_1000129288.pdf
├── requirements.txt, requirements-app.txt, Dockerfile, .dockerignore, .gitignore
├── configs/config.yaml        all settings and the experiment list
├── src/
│   ├── data_download.py       fetch + preprocess blockchain.com data into data/
│   ├── simulator.py           mempool / block simulator (weight units)
│   ├── env.py                 Gymnasium environment, observation, reward
│   ├── policies.py            static, rule-based, LSTM and RL policies
│   ├── dl_baseline.py         LSTM baseline training
│   ├── train.py               RL training with MLflow
│   ├── evaluate.py            held-out comparison of all policies
│   ├── predict.py             CSV -> recommended limits
│   ├── mlflow_ui.py           starts the MLflow UI on ./mlruns
│   └── utils.py
├── app/app.py                 Streamlit UI
├── notebooks/exploration.ipynb
├── samples/sample_network_states.csv
├── mlruns/                    MLflow evidence (committed)
├── models/                    small trained models
├── artifacts/                 evaluation tables and plots
├── screenshots/
└── data/.gitkeep              data is downloaded, never committed
```

## 11. Limitations and future work

* **Simulator, not mainnet.** Results hold for the simulator's assumptions (Poisson arrivals, log-normal fees, greedy block templates, a simple stale-risk model). Real miners, fee estimation and user behaviour adapt to the limit.
* **Daily data only.** blockchain.com gives daily (and sampled mempool) values, so intraday patterns and surges are modelled, not measured.
* **Reward weights are a design choice.** Changing the size penalty changes what "best" means; the comparison table reports the raw metrics so readers can judge.
* **Consensus is out of scope.** A real adaptive limit would need a soft or hard fork and must be robust to miners gaming it (e.g. stuffing blocks to raise the limit). BlockTune only studies whether learned limits *could* help.
* **Short training.** 30k steps per run keeps training under half an hour; longer training and more seeds would give tighter results.
* **Future work:** per-block data from a full node or mempool.space, multiple random seeds with confidence intervals, an adversarial miner in the simulator, offline RL from historical data, and an Optuna search over reward weights.

## 12. Final report

`SICIP_Sumaiya_1000129288.pdf` (made from `SICIP_TEMPLATE_final_report.docx`) and `final_report.md` are in the repository root.
