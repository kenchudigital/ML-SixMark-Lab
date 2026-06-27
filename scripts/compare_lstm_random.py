import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from utils import (
    clean_mark_six_data,
    run_random_backtest,
    run_random_backtest_monte_carlo,
)

TARGET_YEAR = 2021
SEQ_LENGTH = 7
TRAIN_SIZE = 0.8
PICK_COUNT = 7
MAX_NUMBER = 49
TICKET_PRICE = 10


def draws_to_multihot(draws, max_number=49):
    encoded = np.zeros((len(draws), max_number), dtype=np.float32)
    for row_index, row in enumerate(draws):
        for number in row:
            number = int(number)
            if 1 <= number <= max_number:
                encoded[row_index, number - 1] = 1.0
    return encoded


def create_sequences(encoded_draws, seq_length):
    xs, ys = [], []
    for i in range(len(encoded_draws) - seq_length):
        xs.append(encoded_draws[i : i + seq_length])
        ys.append(encoded_draws[i + seq_length])
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def main():
    raw_df = pd.read_json(REPO_ROOT / "data/data.json")
    draw_df = clean_mark_six_data(raw_df, target_year=TARGET_YEAR, include_special=True)
    draw_values = draw_df.values
    encoded_draws = draws_to_multihot(draw_values, max_number=MAX_NUMBER)
    X, _ = create_sequences(encoded_draws, SEQ_LENGTH)
    actual_y = draw_values[SEQ_LENGTH:]
    train_size = int(len(X) * TRAIN_SIZE)
    actual_y_test = actual_y[train_size:]

    result_files = sorted((REPO_ROOT / "output").glob("lstm_multilabel_top7_*.json"))
    lstm_summary = None
    if result_files:
        with open(result_files[-1], encoding="utf-8") as f:
            saved = json.load(f)
        lstm_summary = saved["backtest_summary"]

    random_summary = run_random_backtest(
        actual_y_test,
        pick_count=PICK_COUNT,
        ticket_price=TICKET_PRICE,
        seed=42,
    )
    random_mc = run_random_backtest_monte_carlo(
        actual_y_test,
        simulations=1000,
        pick_count=PICK_COUNT,
        ticket_price=TICKET_PRICE,
        base_seed=42,
    )

    print("Test draws:", len(actual_y_test))
    print()
    if lstm_summary:
        print("LSTM (saved run):")
        for key, value in lstm_summary.items():
            print(f"  {key}: {value}")
    else:
        print("No saved LSTM result found")

    print()
    print("Random (seed=42):")
    for key, value in random_summary.items():
        print(f"  {key}: {value}")

    print()
    print("Random Monte Carlo (1000 runs):")
    print(f"  final_earn_mean: {random_mc['final_earn_mean']:.2f}")
    print(f"  final_earn_std: {random_mc['final_earn_std']:.2f}")
    print(f"  final_earn_min: {random_mc['final_earn_min']}")
    print(f"  final_earn_max: {random_mc['final_earn_max']}")
    print(f"  total_reward_mean: {random_mc['total_reward_mean']:.2f}")
    print(f"  earn_ratio_mean: {random_mc['earn_ratio_mean']:.2f}%")

    if lstm_summary:
        lstm_earn = lstm_summary["final_earn"]
        random_earn = random_summary["final_earn"]
        mc_mean = random_mc["final_earn_mean"]
        mc_std = random_mc["final_earn_std"]
        z_score = (lstm_earn - mc_mean) / mc_std if mc_std else 0

        print()
        if lstm_earn > random_earn:
            winner = "LSTM"
        elif lstm_earn < random_earn:
            winner = "Random"
        else:
            winner = "Tie"
        print(f"Better than one random run (seed=42): {winner}")
        print(f"LSTM vs random MC z-score: {z_score:.2f}")
        print(f"LSTM better than random MC mean: {lstm_earn > mc_mean}")


if __name__ == "__main__":
    main()
