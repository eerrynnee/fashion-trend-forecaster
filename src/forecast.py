"""Glue between the parts: classifier -> facts -> rules -> forecast.

  train_classifier(series, cutoff)  k-NN trained only on what was known at the cutoff
  forecast_item(x_past, model, pooled)  stage + cycle facts + forward chaining
"""
import numpy as np
import pandas as pd

from src import config
from src.autolabel import label_series
from src.baselines import yearly_trend
from src.cycles import cycle_facts
from src.evaluate_knn import choose_k
from src.features import FEATURES, FIRST_USABLE, features_at
from src.knn import KNNClassifier
from src.timeseries import all_months
from src.rules import forward_chain

LABEL_SETTLE = 12   # labels for the last 12 months before a cutoff are not trusted for training


def training_rows(series_past):
    """Feature rows + stage labels using only the data in series_past.
    The labels are made by the same rules, applied to the cut series, so they
    cannot use anything after the cutoff."""
    months = all_months()
    rows = []
    for slug, x in series_past.items():
        stages = label_series(x)
        last = len(x) - 1 - LABEL_SETTLE
        for t in range(FIRST_USABLE, last + 1):
            rows.append([slug, months[t], stages[t]] + features_at(x, t))
    return pd.DataFrame(rows, columns=["slug", "month", "stage"] + FEATURES)


def train_classifier(series_past, k=None):
    df = training_rows(series_past)
    if k is None:
        k, _ = choose_k(df, np.random.default_rng(config.SEED))
    model = KNNClassifier(k=k).fit(df[FEATURES].values, df["stage"].values)
    model.rows_ = df[["slug", "month", "stage"]].reset_index(drop=True)   # for showing neighbours
    return model, k


def forecast_item(x_past, model, pooled):
    """Forecast for one item at the last month of x_past. Returns (facts, trace, neighbours)."""
    x_past = np.asarray(x_past, dtype=float)
    t = len(x_past) - 1
    feats = features_at(x_past, t)
    idx, dist = model.neighbours([feats])
    stage, conf = model.vote(idx, dist)

    facts = {"stage": str(stage[0]), "stage_confidence": float(conf[0]),
             "trend_direction": yearly_trend(x_past),
             "recent_mean": float(x_past[-12:].mean()),
             "slope36": feats[FEATURES.index("slope36")]}
    facts.update(dict(zip(FEATURES, feats)))
    facts.update(cycle_facts(x_past, pooled))
    final, trace = forward_chain(facts)
    return final, trace, (idx[0], dist[0])
