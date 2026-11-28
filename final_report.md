# BlockTune: Learning Adaptive Bitcoin Block Weight Limits with Reinforcement Learning

Final Capstone Project, SICIP Batch 2, BRAC University  
Submitted by **Sumaiya**, Trainee ID 1000129288, 28 November 2026  
Repository: https://github.com/Sumaiya2000/blocktune

## 1. Introduction


### 1.1 Brief Introduction

BlockTune is a reinforcement learning (RL) project in the area of sequential decision making on time-series data. Bitcoin limits every block to 4 million weight units (WU). The limit does not change with demand, so when many users want to transact, a backlog builds up in the mempool and confirmation times grow from minutes to hours.

The project trains an RL agent inside a simulated Bitcoin network to choose the weight limit of each new block from the current network state. The agent is compared with the static 4M WU cap, a rule-based adaptive limit and a deep learning baseline (an LSTM demand forecaster). The simulator is calibrated with three years of daily network statistics from blockchain.com.

The final system downloads the data, trains and evaluates all policies with MLflow tracking, and serves a Dockerized Streamlit app. In the app a user enters or uploads network states and sees the limit each policy recommends, or runs all policies through the same simulated day.

The project builds on our 2023 BSc thesis, which tuned the legacy 1 MB block size with RL. BlockTune updates the idea to today's rules (SegWit block weight, 3.125 BTC subsidy after the 2024 halving) and rewrites the simulator.


### 1.2 Problem Statement

A fixed block limit cannot be right for every level of demand. If it is too small, fees and waiting times rise during demand surges. If it is too large, block space is wasted when demand is low, and every node must store, validate and relay larger blocks, which raises costs and the risk of stale blocks.

- Input: a network state: mempool size and transaction count, incoming transaction rate, median and next-block fee rates, last block utilization, current limit, last confirmation time and hour of day (one state, or a CSV/Excel file of consecutive states).
- Output: the recommended block weight limit in million WU from each policy, and for a simulated day the resulting confirmation time, block utilization, miner revenue, stale-block risk and backlog.
- Users: blockchain researchers, protocol designers and students who want to study adaptive block limits before any real protocol change.
- Why it matters: block space is Bitcoin's scarcest resource. Studying adaptive limits in simulation shows the trade-offs between user waiting time, miner revenue and node cost without touching the live network.

### 1.3 Objectives

- Build a fast, data-calibrated Bitcoin mempool simulator and a Gymnasium environment in weight units.
- Train RL agents (SAC and PPO) with different hyperparameters and track all runs with MLflow.
- Compare the agents with a static cap, a rule-based adaptive limit and an LSTM baseline on held-out days.
- Serve the prediction pipeline through a Streamlit UI packaged with Docker.
- Keep the project reproducible from a fresh clone: automatic data download, a single config file, fixed seeds.

## 2. Dataset and Preparation


### 2.1 Dataset Description

- Name and source: Bitcoin network statistics from blockchain.com (https://www.blockchain.com/explorer/assets/btc), fetched through the public Charts API.
- Charts: n-transactions, n-transactions-per-block, avg-block-size, mempool-count, mempool-size, transaction-fees, miners-revenue, avg-confirmation-time, difficulty and hash-rate.
- Number of samples: 1,091 daily rows (29 November 2023 to 26 November 2026), one row per day after merging the charts. The most recent 218 days are the test set.
- Type: tabular time series, one row per day. There are no class labels: the data calibrates the simulator, and the RL agent learns from reward instead of labels.
- Target/output: the block weight limit (continuous, 1M to 16M WU). For the LSTM baseline the target is the average demand (WU) over the next six blocks.

### 2.2 Data Access

The script src/data_download.py requests each chart for the last three years, retries on network errors, stores the raw JSON responses in data/raw/ and writes the merged daily table to data/processed/network_daily.csv. The data/ folder is listed in .gitignore, so only the script is committed. For offline testing the script has a --synthetic option that creates a clearly labelled synthetic table; the reported results use the real data.


### 2.3 Preprocessing

- Resampling: intraday mempool points are averaged to one value per day; all charts are joined on the date.
- Missing values: gaps are forward-filled and then back-filled; days without transactions, block size or fees are dropped.
- Derived features: weight per transaction (block size × 2.5 WU per byte ÷ transactions per block), demand per block (confirmed transactions plus mempool growth, times weight), average fee rate in sat/vB and mempool weight.
- Split: by time. The most recent 20% of days are the test set. The last 10% of the remaining days are used for validation during RL training.
- Observation scaling: the 11 environment features are log-scaled or divided by 4M WU so they are of order one; the hour of day is encoded with sine and cosine.

## 3. Methodology


### 3.1 Course Techniques Used


| Technique | Where used |
|---|---|
| Data download and preprocessing | src/data_download.py |
| Exploratory data analysis | notebooks/exploration.ipynb |
| Reinforcement learning (SAC, PPO) in a custom Gymnasium environment | src/simulator.py, src/env.py, src/train.py |
| Deep learning: LSTM sequence model (PyTorch) | src/dl_baseline.py |
| Hyperparameter comparison (algorithm, learning rate, gamma, network size) | configs/config.yaml, src/train.py |
| MLflow experiment tracking | src/train.py, src/dl_baseline.py, src/evaluate.py, mlruns/ |
| Evaluation against baselines on held-out data | src/evaluate.py |
| Prediction pipeline | src/predict.py |
| UI model serving (Streamlit) | app/app.py |
| Dockerized prediction app | Dockerfile, requirements-app.txt |


### 3.2 Model Architecture

Environment. One step is one block. Block intervals are exponential with a mean of 600 s. Transactions arrive as a Poisson process whose rate follows the day's real demand, with a day/night cycle and random demand surges. Fee rates and transaction weights are log-normal around the day's real averages. Miners fill blocks greedily by fee rate up to the limit. Stale-block risk grows with block weight, so expected miner revenue is (subsidy + fees) × (1 − stale probability).

Action and reward. The action a in [−1, 1] maps to a limit of 4M × 2^(2a), i.e. 1M to 16M WU. The reward is 0.5 × revenue gain + 1.0 × utilization − 1.0 × backlog − 0.5 × size cost − 0.2 × limit change, where the size cost (limit/4M − 1)² applies only above 4M WU and represents node and bandwidth cost.

RL agents (Stable-Baselines3). SAC: actor and twin critics are MLPs ([128,128] or [256,256]), Adam optimizer, replay buffer of 100k steps, entropy tuned automatically. PPO: MLP [128,128], 1,440 steps per update, clipped objective. No pretrained weights are used.

LSTM baseline. One LSTM layer (64 units) over the last 12 observations, followed by a 32-unit ReLU layer and a linear output. It is trained with MSE loss and Adam (learning rate 0.001) to forecast average demand over the next 6 blocks. The limit is then the forecast × 1.05 plus 10% of the backlog.

Rule-based baseline. Increase the limit by 10% when the last block was at least 95% full and more than one block of transactions is waiting; decrease it by 5% when utilization is below 60%.


### 3.3 Training Strategy

Each RL episode is one simulated day (144 blocks) drawn from a random training day with a random seed. Three runs are trained for 30,000 steps each: SAC with learning rate 3e-4 and gamma 0.95, SAC with learning rate 1e-3, gamma 0.99 and a larger network, and PPO with learning rate 3e-4 and gamma 0.95. Every 5,000 steps the current policy is scored on five validation days and the score is logged to MLflow.

The LSTM is trained for 15 epochs on sequences generated by running the simulator on training days, with 15% held out for validation.

Best model selection: sac_lr3e-4_g0.95 had the highest final validation reward (59.3), ahead of sac_lr1e-3_g0.99 (30.5) and ppo_lr3e-4_g0.95 (−294.7), so it is the main RL agent. All runs are still compared on the test days.


## 4. Experiments and Results


### 4.1 MLflow Tracking

All runs use a local file store in mlruns/, which is committed to the repository. There are three experiments:

- BlockTune-RL-training (4 runs: the three experiments and one 3,000-step smoke test): parameters (algorithm, learning rate, gamma, batch size, network size, timesteps, reward weights, simulator settings); metrics (episode reward, block utilization, average limit and backlog per episode, validation reward every 5,000 steps, final validation metrics, training time); artifacts (model zip, config file, learning-curve plot).
- BlockTune-LSTM-baseline: window, hidden size, epochs and learning rate; train and validation MSE per epoch; test MAE, RMSE and R², with a naive moving-average forecast for reference; model weights and loss/forecast plots.
- BlockTune-evaluation: every metric for every policy on the test days, comparison plots and result tables.
Best run: sac_lr3e-4_g0.95, with a final validation reward of 59.3 and an average confirmation time of 27.7 minutes on the validation days. It trained in 7.0 minutes. It was selected because it had the highest validation reward of the three experiments. sac_lr1e-3_g0.99 reached 30.5 (39.0 minutes), and ppo_lr3e-4_g0.95 reached −294.7 (49.5 minutes). The 45.8-second run is the smoke test.


![Figure 1. MLflow runs in the BlockTune-RL-training experiment, with final validation confirmation time and reward.](screenshots/mlflow_runs.png)
*Figure 1. MLflow runs in the BlockTune-RL-training experiment, with final validation confirmation time and reward.*


![Figure 2. Training metrics per episode and validation reward every 5,000 steps for the three runs.](screenshots/training_result.png)
*Figure 2. Training metrics per episode and validation reward every 5,000 steps for the three runs.*


![Figure 3. Run page of ppo_lr3e-4_g0.95 in MLflow, showing logged metrics, tags and source commit.](screenshots/mlflow_run_detail.png)
*Figure 3. Run page of ppo_lr3e-4_g0.95 in MLflow, showing logged metrics, tags and source commit.*


### 4.2 Evaluation Results

All policies were run on the same 30 held-out test days with identical demand. Mean values per day (wait incl. pending also counts transactions still unconfirmed at the end of the day):


| Policy | Avg conf. (min) | Wait incl. pending (min) | Util. (%) | Revenue (BTC) | Avg limit (MWU) | Reward |
|---|---|---|---|---|---|---|
| static_4M | 88.6 | 186.0 | 99.2 | 3.139 | 4.00 | −311.2 |
| rule_adaptive | 34.7 | 34.9 | 66.0 | 3.136 | 8.84 | −90.9 |
| lstm_forecast | 35.1 | 35.6 | 81.6 | 3.136 | 6.69 | 22.6 |
| rl_ppo_lr3e-4_g0.95 | 56.9 | 331.0 | 99.7 | 3.137 | 1.37 | −366.3 |
| rl_sac_lr1e-3_g0.99 | 44.9 | 45.9 | 94.1 | 3.136 | 5.85 | −6.6 |
| rl_sac_lr3e-4_g0.95 | 39.8 | 41.7 | 90.1 | 3.136 | 5.93 | 11.9 |

The static 4M WU cap keeps blocks almost completely full (99.2%), but it cannot keep up with demand surges. By the end of a test day it leaves about 141M WU of transactions waiting, and once still-pending transactions are counted the average wait is 186 minutes. Every adaptive policy except PPO avoided most of this backlog.

The best RL agent, SAC with learning rate 3e-4 and gamma 0.95, cut the average confirmation time from 88.6 to 39.8 minutes (55% lower) and the end-of-day backlog from 141M to 25M WU. It did this with a fairly small average limit of 5.9M WU, and blocks stayed 90% full. The LSTM forecast baseline had the highest overall reward (22.6 against 11.9 for SAC). It cleared the backlog slightly faster (35.1 minutes) but used larger blocks (6.7M WU on average) that were less full (81.6%). The rule-based limit had the lowest confirmation time (34.7 minutes), but it grew the limit to 8.8M WU while blocks were only 66% full, so the size penalty pulled its reward down to −90.9.

The PPO agent did not learn a useful policy in 30,000 steps. It shrank the limit to about 1.4M WU, so the backlog grew to 179M WU and the wait including pending transactions reached 331 minutes. Its 56.9-minute confirmation time looks reasonable only because many transactions were never confirmed. Its learning curve (Figure 4) stays around −300 with no upward trend. PPO learns only from its most recent experience, while SAC reuses past experience from a replay buffer, so PPO probably needs much longer training here.

Expected miner revenue was almost the same for all policies (3.136–3.139 BTC per block). The 3.125 BTC subsidy dominates, and fees and stale-block risk (0.2–0.6%) change it very little.


![Figure 4. Learning curve of the PPO run logged as an MLflow artifact: episode reward, 10-episode moving average and validation reward.](artifacts/learning_curve_ppo_lr3e-4_g0.95.png)
*Figure 4. Learning curve of the PPO run logged as an MLflow artifact: episode reward, 10-episode moving average and validation reward.*


## 5. Prediction App and Docker


### 5.1 Prediction Pipeline

- Input: one network state typed into a form, or a CSV/Excel file of consecutive states (a sample file, samples/sample_network_states.csv, is included).
- Preprocessing: src/predict.py converts user units (vMB, tx/s, sat/vB, %) to the simulator's units, keeps a moving average of arrivals across rows and builds the same 11-value observation used in training.
- Model output: each policy returns a limit. RL agents run their trained network deterministically; the LSTM uses the last 12 rows as its history window; the rule and static policies apply their formulas.
- Display: a table and chart of the recommended limit (M WU) per policy, per row for uploaded files, with a CSV download of the results.

### 5.2 Prediction UI

The UI is built with Streamlit and has four tabs: Single state (form plus Recommend limits button), Upload CSV (file upload, results table, line chart and download), Simulate a day (all policies run through the same 144 blocks with a chosen demand level, showing limit and backlog curves and a metrics table) and Evaluation results (the held-out test table and plots).

Figure 5 shows a congested state: a 45 vMB backlog (45 blocks' worth) and demand about twice the current capacity. The LSTM baseline jumps to the 16M WU maximum and the rule adds 10%. Both SAC agents stay just under 4M WU and PPO recommends 1.2M WU. This state is outside what the agents saw in training, which is discussed under limitations. In the uploaded 24-hour sample (Figure 6), the SAC agents raise the limit to 9–12M WU during the congested hours and return to about 4M WU afterwards.


![Figure 5. Single-state tab: recommended limit from each policy for one network state.](screenshots/demo_output.png)
*Figure 5. Single-state tab: recommended limit from each policy for one network state.*


![Figure 6. Upload CSV tab with the bundled 24-hour sample: recommendations per row and per policy.](screenshots/demo_upload.png)
*Figure 6. Upload CSV tab with the bundled 24-hour sample: recommendations per row and per policy.*


### 5.3 Docker Serving

The repository contains a Dockerfile that builds a Python 3.11 image with CPU-only PyTorch and the slim dependency list in requirements-app.txt, copies the code, config, trained models, sample input and evaluation results, and starts Streamlit on port 8501. The README gives the build and run commands. Figure 7 shows the container started with docker run and the app served at localhost:8501.


![Figure 7. The Dockerized Streamlit app running (left) with the docker run command and container log (right).](screenshots/docker_app_running.png)
*Figure 7. The Dockerized Streamlit app running (left) with the docker run command and container log (right).*


## 6. Repository and Reproducibility


### 6.1 Repository Structure

- README.md, final_report.md and the PDF report in the root
- requirements.txt, requirements-app.txt, .gitignore, .dockerignore, Dockerfile
- src/: data download, simulator, environment, policies, LSTM training, RL training, evaluation, prediction, MLflow UI launcher
- app/: Streamlit app; configs/: config.yaml; notebooks/: exploration notebook; samples/: sample input
- mlruns/: MLflow runs; models/: small trained models; artifacts/: evaluation tables and plots; screenshots/
- data/: only a .gitkeep file; the data is downloaded locally

### 6.2 GitHub Rules

The .gitignore excludes the downloaded data, virtual environments, Python caches, checkpoints and logs. mlruns/ is deliberately not ignored. The committed models are small (under 5 MB each) so the Docker app works right after cloning; they can also be regenerated with the training scripts. No credentials or API keys are needed or stored.


### 6.3 Reproducibility

A reviewer clones the repository, creates a virtual environment and installs requirements.txt, runs the download script to fill data/, trains the LSTM baseline and the RL agents, opens the MLflow UI to review the runs, runs the evaluation script, and finally builds and runs the Docker image to use the app. All settings are in configs/config.yaml and all random seeds are fixed, so the simulated demand for each evaluation day is the same on every run.


## 7. Limitations and Future Work


### 7.1 Limitations

- The agent is trained and tested in a simulator. Real miners, wallets and fee estimators would react to a changing limit in ways the model does not capture.
- The public data is daily, so intraday patterns and surges are modelled rather than measured.
- The reward weights are a design choice; another weighting would change which policy looks best. The raw metrics are reported for this reason.
- Consensus and incentives are out of scope: a real adaptive limit would need a protocol change and must resist miners filling blocks to push the limit up.
- Training is short (30k steps per run, one seed), so results have some variance.
- The agents only see states similar to those in the simulator. For extreme states, such as the 45-block backlog in Figure 5, the SAC agents recommended about 3.9M WU, below the static cap, which is not sensible. More varied training states, or clipping the action to at least 4M WU when a backlog exists, would address this.

### 7.2 Future Improvements

- Use per-block data from a full node or mempool.space instead of daily averages.
- Train with several random seeds and report confidence intervals.
- Add an adversarial miner to the simulator to test whether policies can be gamed.
- Search the reward weights and RL hyperparameters with Optuna.
- Try offline RL on historical data and a recurrent policy for the agent.

## 8. Conclusion

BlockTune studies whether Bitcoin's fixed 4M WU block limit could be replaced by a learned, adaptive limit. We built a fast simulator calibrated with three years of blockchain.com data, trained SAC and PPO agents with MLflow tracking, and compared them with a static cap, a rule-based adaptive limit and an LSTM forecasting baseline on held-out days.

On 30 held-out test days, adaptive limits cut the average confirmation time by more than half compared with the static 4M cap. The best SAC agent did this with the smallest extra block space (5.9M WU on average, blocks 90% full). The LSTM forecast baseline achieved the best overall reward, and PPO did not learn a useful policy within the training budget.

The Dockerized Streamlit app makes the work usable: a user can enter or upload network states and compare the recommended limits, or watch all policies handle the same simulated day. We learned how to design a custom RL environment and reward, how much the reward design shapes the outcome, and how to package a full ML pipeline with MLflow and Docker so it can be reproduced from a fresh clone.

