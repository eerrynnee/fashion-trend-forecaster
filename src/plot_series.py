"""Plot every item's Google Trends curve.

Input : data/processed/series.csv  (made by load_data.py)
Output: results/figures/all_items_grid.png       one small chart per item
        results/figures/series_<slug>.png         one large chart per item (label from these)

Run from the repo root (after load_data):
    python -m src.plot_series
"""
import os

import matplotlib

matplotlib.use("Agg")  # save files only, no pop-up windows
import matplotlib.pyplot as plt
import pandas as pd

from src import config


def load_series():
    path = os.path.join(config.PROCESSED_DIR, "series.csv")
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["month"])
    return df


def plot_grid(df):
    cols = 6
    rows = -(-len(config.ITEMS) // cols)  # ceiling division -> 6 rows for 33 items
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 2.2), sharex=True, sharey=True)

    for ax, slug in zip(axes.flat, config.ITEMS):
        item = df[df["slug"] == slug]
        ax.plot(item["date"], item["value"], linewidth=0.9)
        ax.set_title(slug, fontsize=9)
        ax.set_ylim(0, 100)
        ax.tick_params(labelsize=7)

    for ax in list(axes.flat)[len(config.ITEMS):]:  # hide unused panels
        ax.axis("off")

    fig.suptitle("Google Trends interest, 2004-01 to 2025-12 (each item scaled to its own max = 100)")
    fig.tight_layout()
    out = os.path.join(config.FIGURES_DIR, "all_items_grid.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved", out)


def plot_each(df):
    for slug in config.ITEMS:
        item = df[df["slug"] == slug].copy()
        smooth = item["value"].rolling(3, center=True, min_periods=1).mean()

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(item["date"], item["value"], color="lightgray", linewidth=1, label="monthly")
        ax.plot(item["date"], smooth, linewidth=1.8, label="3-month average (label from this)")
        ax.set_title(slug)
        ax.set_ylim(0, 105)
        ax.set_ylabel("interest (0-100)")
        ax.grid(alpha=0.3)
        # a tick every year makes it easy to read off start/end months for labels
        ax.set_xticks(pd.date_range("2004-01-01", "2026-01-01", freq="YS"))
        ax.set_xticklabels([str(y) for y in range(2004, 2027)], rotation=90, fontsize=8)
        ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(config.FIGURES_DIR, f"series_{slug}.png"), dpi=120)
        plt.close(fig)
    print(f"Saved {len(config.ITEMS)} single-item charts to {config.FIGURES_DIR}")


def main():
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    df = load_series()
    plot_grid(df)
    plot_each(df)


if __name__ == "__main__":
    main()
