# ML-SixMark-Lab

[![Six Marks Banner](img/sixmarks_banner.jpg)](img/sixmarks_banner.jpg)

## Project Overview

This repository explores Machine Learning techniques on Hong Kong Mark Six lottery data. It is an educational experiment, not a betting system.

**Lottery outcomes are inherently random. No model can reliably predict winning numbers. Do not use this code for gambling or financial decisions.**

## Setup

From the repo root:

```bash
conda create -n ml-sixmark-lab python=3.10 -y
conda activate ml-sixmark-lab
pip install -r requirements.txt
```

Update lottery data before running notebooks:

```bash
python scripts/update_data.py
```

Rebuild full historical data from scratch (1976 to current year):

```bash
python scripts/build_historical_data.py
# optional: also save per-year CSV files
python scripts/build_historical_data.py --save-year-csv
```

## Project Structure

| Path | Description |
|------|-------------|
| `LSTM_model.ipynb` | Original LSTM model (regression, 7-number output) |
| `LSTM_model_v2.ipynb` | Improved LSTM model (49 sigmoid outputs, top-7 unique picks) |
| `Frequency_Analysis.ipynb` | Statistical test for whether recent hot numbers help predict the next draw |
| `scraper.ipynb` | Legacy one-time notebook to build full history (prefer `scripts/build_historical_data.py`) |
| `scripts/utils.py` | Shared helpers: rewards, data cleaning, random baseline backtest |
| `scripts/compare_lstm_random.py` | Standalone LSTM vs random comparison script |
| `scripts/update_data.py` | Fetch latest draw data into `data/data.json` |
| `scripts/build_historical_data.py` | Rebuild full `data/data.json` from nfd.com.tw |
| `output/` | Saved JSON results and model checkpoints |
| `record/lstm/` | Hyperparameter search records from v1 notebook |

## Models

### LSTM V1 (`LSTM_model.ipynb`)

- Predicts 7 numbers directly with MSE loss
- Uses `MinMaxScaler` and post-processing to fix duplicate numbers
- Observed issue: predictions cluster around similar values and repeat across runs

Initial single-run result (likely random chance):

- Tickets: 341
- Spending: $3,410
- Reward: $3,880
- Net: +$470 (13.78%)

### LSTM V2 (`LSTM_model_v2.ipynb`) — Recommended

Architecture:

```text
Input(7, 49) -> LSTM(64) -> Dropout(0.3) -> Dense(49, sigmoid)
```

- Each draw is encoded as a 49-column multi-hot vector (numbers 1–49)
- Model outputs a score per number; top 7 unique numbers are selected
- No duplicate repair needed
- Loss: `binary_crossentropy`, Optimizer: `adam`
- Backtest cost assumption: 7 numbers x $10 = $70 per prediction

Latest backtest (125 test draws, 2021+ data):

| Method | Total Spend | Total Reward | Net Earn | Return |
|--------|-------------|--------------|----------|--------|
| LSTM V2 | $8,750 | $520 | -$8,230 | -94.06% |
| Random (seed=42) | $8,750 | $480 | -$8,270 | -94.51% |
| Random MC mean (1000 runs) | $8,750 | $746 | -$8,004 | -91.47% |

**Conclusion:** V2 is structurally better than V1, but still loses money. It does not consistently beat random selection. Different runs can vary widely due to lottery randomness.

Run the comparison script:

```bash
conda activate ml-sixmark-lab
python scripts/compare_lstm_random.py
```

## Frequency Analysis

`Frequency_Analysis.ipynb` checks whether numbers that appeared frequently in the previous 20 draws are more likely to appear in the next draw.

Parameters:

- `TARGET_YEAR = 2021`
- `LOOKBACK = 20`
- `PICK_COUNT = 7`
- Hot numbers: appeared `>= 4` times in previous 20 draws
- Cold numbers: appeared `<= 1` time in previous 20 draws

Hot vs cold result:

| Group | Samples | Appeared Next | Next Appearance Rate |
|-------|---------|---------------|----------------------|
| Hot >= 4 | 9,179 | 1,358 | 14.79% |
| Cold <= 1 | 5,958 | 850 | 14.27% |

Statistical test:

- z-score: `0.8993`
- p-value: `0.3685`
- Random baseline: `7 / 49 = 14.29%`

The hot number rate is only slightly higher than the cold number rate, and the p-value is not significant. This suggests that recent frequency does not provide strong predictive power.

Frequency strategy backtest:

| Method | Total Spend | Total Reward | Net Earn | Return |
|--------|-------------|--------------|----------|--------|
| Top-7 frequency | $42,770 | $6,960 | -$35,810 | -83.73% |
| Random MC mean (1000 runs) | $42,770 | $19,712 | -$23,058 | -53.91% |

Latest top-frequency prediction:

```text
[7, 10, 16, 20, 34, 41, 47]
```

**Conclusion:** The frequency strategy still loses money and does not beat the random Monte Carlo average. It is useful as a statistical baseline, but not as a reliable prediction method.

## Output Files

Each V2 run saves:

- `output/lstm_multilabel_top7_<timestamp>.json` — hyperparameters, training history, backtest rows, random baseline comparison
- `output/checkpoints/lstm_multilabel_top7_<timestamp>.keras` — best model checkpoint
- `output/frequency_persistence_top7_<timestamp>.json` — frequency analysis statistics, hot/cold test, and random baseline comparison

## Status

- [x] LSTM V1 notebook
- [x] LSTM V2 notebook (multi-label, unique number selection)
- [x] Frequency analysis notebook
- [x] Shared utilities (`scripts/utils.py`)
- [x] Random baseline comparison
- [x] Checkpoint and JSON result export

## Disclaimer

The Hong Kong Mark Six lottery is a game of chance. Results from these models should not be treated as predictions. **Gambling can be addictive and financially harmful. Please gamble responsibly.**