"""Forecast 2026 for every jeans style, using all data up to December 2025.

Unlike the backtest, these forecasts cannot be checked yet: they are the system's
prediction for what comes next. For each style, the classifier is trained on the
other styles only, so the style's own answer is derived, not looked up.

Output: results/tables/forecast_2026.csv
        slug, stage, confidence, direction (next 12 months), conclusion,
        revival window, action, rules fired

Run from the repo root:
    python -m src.forecast_2026
"""
import os

import pandas as pd

from src import config
from src.cycles import pooled_gap_stats
from src.forecast import forecast_item, train_classifier
from src.timeseries import all_months, load_series


def fmt_window(win, months):
    if not win:
        return None
    start = pd.Period(months[0], freq="M")
    return f"{start + int(win[0])}..{start + int(win[1])}"


def main():
    series = load_series()
    months = all_months()
    rows = []
    for slug in config.ITEMS:
        others = {s: series[s] for s in config.ITEMS if s != slug}
        model, k = train_classifier(others)
        pooled = pooled_gap_stats(others)
        facts, trace, _ = forecast_item(series[slug], model, pooled)
        rows.append({
            "slug": slug, "stage": facts["stage"],
            "confidence": round(facts["stage_confidence"], 2),
            "direction_2026": facts.get("direction"), "conclusion": facts["conclusion"],
            "revival_window": fmt_window(facts.get("revival_window"), months),
            "action": facts.get("action"),
            "rules_fired": " > ".join(step["rule"].split(" ")[0] for step in trace),
        })
        print(f"  {slug:<20} {facts['stage']:<9} -> {facts.get('direction'):<4} | {facts['conclusion']}")
    df = pd.DataFrame(rows)
    os.makedirs(config.TABLES_DIR, exist_ok=True)
    df.to_csv(os.path.join(config.TABLES_DIR, "forecast_2026.csv"), index=False)
    print(f"Saved {len(df)} forecasts to results/tables/forecast_2026.csv")


if __name__ == "__main__":
    main()
