#!/usr/bin/env python3
"""Reproducible Phase 1 Pareto analysis for warehouse wage/staffing decisions.

The CSV is synthetic scenario data generated from documented assumptions.
Both objectives are maximized: profit per step and order-completion rate.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "synthetic_warehouse_scenarios.csv"
IMAGE_DIR = ROOT / "images"
OBJECTIVES = ["profit_per_step", "completion_rate"]


def is_dominated(row, frame, objectives=OBJECTIVES):
    """Return True if another row is >= on all objectives and > on at least one."""
    others = frame[objectives].to_numpy(dtype=float)
    target = row[objectives].to_numpy(dtype=float)
    return bool(np.any(np.all(others >= target, axis=1) & np.any(others > target, axis=1)))


def analyze(data_path=DATA):
    df = pd.read_csv(data_path)
    required = {"scenario_id", "wage_per_worker_step", "staffing_level",
                "order_arrival_rate", "avg_order_value", *OBJECTIVES, "workload_gap"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df[list(required)].isnull().any().any():
        raise ValueError("Dataset contains missing values.")
    if len(df) < 50 or len(df) > 150:
        raise ValueError(f"Expected 50-150 scenarios, found {len(df)}.")
    if not df["completion_rate"].between(0, 1).all():
        raise ValueError("Completion rate must be between 0 and 1.")
    df = df.copy()
    df["is_pareto"] = [not is_dominated(row, df) for _, row in df.iterrows()]
    return df


def choose_strategies(df):
    frontier = df[df.is_pareto].copy()
    # Normalize objective values to [0,1] before combining unlike units.
    for col in OBJECTIVES:
        span = df[col].max() - df[col].min()
        frontier[col + "_norm"] = (frontier[col] - df[col].min()) / (span if span else 1)
    frontier["combined_score"] = frontier["profit_per_step_norm"] + frontier["completion_rate_norm"]
    frontier["equity_gap"] = (frontier["profit_per_step_norm"] - frontier["completion_rate_norm"]).abs()
    weighted = 0.4 * frontier["profit_per_step_norm"] + 0.6 * frontier["completion_rate_norm"]
    picks = {
        "Balanced (max total normalized)": frontier.loc[frontier["combined_score"].idxmax()],
        "Equity (smallest normalized gap)": frontier.loc[frontier["equity_gap"].idxmin()],
        "Profit priority": frontier.loc[frontier["profit_per_step"].idxmax()],
        "Service priority": frontier.loc[frontier["completion_rate"].idxmax()],
        "Custom weighted (40% profit / 60% service)": frontier.loc[weighted.idxmax()],
    }
    return pd.DataFrame([
        {"strategy": name, **{c: row[c] for c in
         ["wage_per_worker_step", "staffing_level", "order_arrival_rate",
          "profit_per_step", "completion_rate", "workload_gap"]}}
        for name, row in picks.items()
    ])


def make_visualization(df, strategies):
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    efficient, dominated = df[df.is_pareto], df[~df.is_pareto]
    axes[0].scatter(dominated["wage_per_worker_step"], dominated["staffing_level"],
                    label="Dominated", alpha=.65)
    axes[0].scatter(efficient["wage_per_worker_step"], efficient["staffing_level"],
                    label="Pareto efficient", marker="D", s=65)
    axes[0].set(xlabel="Wage per worker per step ($)", ylabel="Staffing level",
                title="1. Decision space")
    axes[0].legend()

    axes[1].scatter(dominated["completion_rate"], dominated["profit_per_step"],
                    label="Dominated", alpha=.65)
    axes[1].scatter(efficient["completion_rate"], efficient["profit_per_step"],
                    label="Pareto frontier", marker="D", s=65)
    ordered = efficient.sort_values("completion_rate")
    axes[1].plot(ordered["completion_rate"], ordered["profit_per_step"],
                 linestyle="--", label="Frontier connection")
    styles = ["s", "P", "^", "v", "*"]
    for (_, row), marker in zip(strategies.iterrows(), styles):
        axes[1].scatter(row["completion_rate"], row["profit_per_step"],
                        marker=marker, s=150, edgecolors="black",
                        label=row["strategy"])
    axes[1].set(xlabel="Order-completion rate", ylabel="Profit per step ($)",
                title="2. Objective space")
    axes[1].legend(fontsize=7)

    ordered_all = df.sort_values("wage_per_worker_step")
    axes[2].plot(ordered_all["wage_per_worker_step"], ordered_all["profit_per_step"],
                 marker="o", label="Profit per step")
    ax2 = axes[2].twinx()
    ax2.plot(ordered_all["wage_per_worker_step"], ordered_all["completion_rate"],
             marker="s", linestyle="--", label="Completion rate")
    axes[2].set(xlabel="Wage per worker per step ($)", ylabel="Profit per step ($)",
                title="3. Wage impact")
    ax2.set_ylabel("Order-completion rate")
    lines, labels = axes[2].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[2].legend(lines + lines2, labels + labels2, loc="best")
    fig.suptitle("Warehouse staffing tradeoffs: profit vs. service", fontsize=15)
    fig.tight_layout()
    output = IMAGE_DIR / "pareto_tradeoff_analysis.png"
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output


def main():
    df = analyze()
    strategies = choose_strategies(df)
    print(f"Scenarios: {len(df)}")
    print(f"Pareto efficient: {int(df.is_pareto.sum())}")
    print(f"Dominated: {int((~df.is_pareto).sum())}")
    print("\nStrategic points:")
    print(strategies.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    dominated = df[~df.is_pareto]
    if not dominated.empty:
        example = dominated.iloc[0]
        better = df[df.is_pareto &
                    (df.profit_per_step >= example.profit_per_step) &
                    (df.completion_rate >= example.completion_rate) &
                    ((df.profit_per_step > example.profit_per_step) |
                     (df.completion_rate > example.completion_rate))].sort_values(
                         ["profit_per_step", "completion_rate"], ascending=False).iloc[0]
        print("\nDominated example and efficient alternative:")
        print(example[["scenario_id", *OBJECTIVES]].to_string())
        print(better[["scenario_id", *OBJECTIVES]].to_string())
    print(f"\nSaved visualization: {make_visualization(df, strategies)}")


if __name__ == "__main__":
    main()
