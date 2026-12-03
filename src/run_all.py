"""Run the whole pipeline in order, from the raw CSVs to every result.

    python -m src.run_all

Takes about 1-2 minutes. Every output in data/processed, data/labels/labels.csv
and results/ is recreated.
"""
import time

from src import (agreement, autolabel, backtest, cycles, evaluate_knn, features, forecast_2026,
                 load_data, plot_series)

STEPS = [
    ("1/9 load raw CSVs", load_data.main),
    ("2/9 label stages with the guide's rules", autolabel.main),
    ("3/9 plot curves with stages", plot_series.main),
    ("4/9 build features", features.main),
    ("5/9 evaluate k-NN (leave-one-item-out)", evaluate_knn.main),
    ("6/9 cycle analysis (revival gaps)", cycles.main),
    ("7/9 backtest the forecaster", backtest.main),
    ("8/9 forecast 2026 from the full data", forecast_2026.main),
    ("9/9 label agreement (hand vs rules)", agreement.main),
]


def main():
    start = time.time()
    for title, step in STEPS:
        print(f"\n===== {title} =====")
        step()
    print(f"\nAll done in {time.time() - start:.0f} s. Results are in results/tables and results/figures.")


if __name__ == "__main__":
    main()
