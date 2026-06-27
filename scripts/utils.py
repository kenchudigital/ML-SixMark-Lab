import math

import numpy as np
import pandas as pd


MAIN_NUMBER_COLUMNS = ["N1", "N2", "N3", "N4", "N5", "N6"]
SPECIAL_NUMBER_COLUMN = "S1"
DRAW_NUMBER_COLUMNS = MAIN_NUMBER_COLUMNS + [SPECIAL_NUMBER_COLUMN]


def six_mark_reward(match_count, verbose=False):
    """Return Hong Kong Mark Six reward for a match count."""
    rewards = {
        6: 8_000_000,
        5.5: 40_000,
        5: 20_000,
        4.5: 9_600,
        4: 640,
        3.5: 320,
        3: 40,
    }

    if verbose:
        messages = {
            6: "中頭獎",
            5.5: "中二獎",
            5: "中三獎",
            4.5: "中四獎",
            4: "中五獎",
            3.5: "中六獎",
            3: "中七獎",
        }
        if match_count in messages:
            print(messages[match_count])

    return rewards.get(match_count, 0)


def calculate_probability(n, k):
    """Return the combination count C(n, k)."""
    return math.comb(n, k)


def calculate_expected_value():
    """Calculate expected value for one Hong Kong Mark Six ticket."""
    total_combinations = calculate_probability(49, 6)
    expected_value = 0

    expected_value += (1 / total_combinations) * six_mark_reward(6)
    expected_value += (
        calculate_probability(6, 5) / total_combinations
    ) * six_mark_reward(5.5)
    expected_value += (
        calculate_probability(6, 5) * calculate_probability(42, 1) / total_combinations
    ) * six_mark_reward(5)
    expected_value += (
        calculate_probability(6, 4) * calculate_probability(42, 1) / total_combinations
    ) * six_mark_reward(4.5)
    expected_value += (
        calculate_probability(6, 4) * calculate_probability(42, 2) / total_combinations
    ) * six_mark_reward(4)
    expected_value += (
        calculate_probability(6, 3) * calculate_probability(42, 2) / total_combinations
    ) * six_mark_reward(3.5)
    expected_value += (
        calculate_probability(6, 3) * calculate_probability(42, 3) / total_combinations
    ) * six_mark_reward(3)

    return expected_value


def clean_mark_six_data(df, target_year, include_special=True):
    """Clean Mark Six draw data and return numeric draw columns."""
    df = df.copy()
    df["YEAR"] = pd.to_numeric(df["YEAR"], errors="coerce")
    df = df[df["YEAR"] >= target_year]
    df = df.dropna(subset=["YEAR"])

    columns = DRAW_NUMBER_COLUMNS if include_special else MAIN_NUMBER_COLUMNS
    df[columns] = df[columns].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=columns)

    return df[columns].astype(int).reset_index(drop=True)


def pick_random_unique_numbers(count=7, max_number=49, rng=None):
    """Pick unique lottery numbers uniformly at random."""
    rng = rng or np.random.default_rng()
    picked = rng.choice(max_number, size=count, replace=False) + 1
    return sorted(picked.astype(int).tolist())


def evaluate_prediction(predicted_numbers, actual_draw):
    """Score a 7-number prediction against one actual draw."""
    main_numbers = set(int(x) for x in actual_draw[:6])
    special_number = int(actual_draw[6])

    match_count = 0.0
    for number in predicted_numbers:
        if number in main_numbers:
            match_count += 1
        elif number == special_number:
            match_count += 0.5

    return match_count, six_mark_reward(match_count)


def summarize_backtest(rewards, pick_count=7, ticket_price=10):
    """Summarize backtest spending, reward, and earn ratio."""
    total_predictions = len(rewards)
    total_spend = total_predictions * pick_count * ticket_price
    total_reward = int(sum(rewards))
    final_earn = total_reward - total_spend
    earn_ratio = final_earn / total_spend * 100 if total_spend else 0.0

    return {
        "buying_predictions": total_predictions,
        "total_spend": int(total_spend),
        "total_reward": total_reward,
        "final_earn": int(final_earn),
        "earn_ratio_percent": float(earn_ratio),
    }


def run_random_backtest(actual_draws, pick_count=7, ticket_price=10, seed=42):
    """Backtest random unique picks on the same test draws."""
    rng = np.random.default_rng(seed)
    rewards = []

    for actual_draw in actual_draws:
        predicted_numbers = pick_random_unique_numbers(
            count=pick_count,
            rng=rng,
        )
        _, reward = evaluate_prediction(predicted_numbers, actual_draw)
        rewards.append(reward)

    return summarize_backtest(rewards, pick_count=pick_count, ticket_price=ticket_price)


def run_random_backtest_monte_carlo(
    actual_draws,
    simulations=1000,
    pick_count=7,
    ticket_price=10,
    base_seed=42,
):
    """Run many random backtests and return summary statistics."""
    summaries = []

    for simulation in range(simulations):
        summary = run_random_backtest(
            actual_draws,
            pick_count=pick_count,
            ticket_price=ticket_price,
            seed=base_seed + simulation,
        )
        summaries.append(summary)

    final_earns = [summary["final_earn"] for summary in summaries]
    total_rewards = [summary["total_reward"] for summary in summaries]
    earn_ratios = [summary["earn_ratio_percent"] for summary in summaries]

    return {
        "simulations": simulations,
        "final_earn_mean": float(np.mean(final_earns)),
        "final_earn_std": float(np.std(final_earns)),
        "final_earn_min": int(np.min(final_earns)),
        "final_earn_max": int(np.max(final_earns)),
        "total_reward_mean": float(np.mean(total_rewards)),
        "total_reward_std": float(np.std(total_rewards)),
        "earn_ratio_mean": float(np.mean(earn_ratios)),
        "earn_ratio_std": float(np.std(earn_ratios)),
        "summaries": summaries,
    }
