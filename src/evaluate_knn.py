"""Evaluate the k-NN stage classifier with leave-one-item-out cross-validation.

For each item:
  1. hold that item out completely (the classifier never sees any of its months);
  2. choose k using only the other items (inner 4-fold split by item);
  3. train on the other items and predict every month of the held-out item.
Then compare with the baselines on exactly the same months.

Outputs (results/tables, results/figures):
  knn_scores.csv           accuracy and macro-F1 per method, F1 per stage
  knn_chosen_k.csv         the k picked in each fold
  knn_predictions.csv      every prediction, for the error analysis
  knn_confusion.csv        confusion matrix of our k-NN
  confusion_knn.png, confusion_slope_rule.png

Run from the repo root (after features):
    python -m src.evaluate_knn
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier

from src import config
from src.baselines import majority_stage, slope_rule_stage
from src.features import FEATURES
from src.knn import KNNClassifier

K_CANDIDATES = [1, 3, 5, 7, 9, 11, 15, 21, 31]
INNER_FOLDS = 4


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=config.STAGES, average="macro", zero_division=0)


def choose_k(df_train, rng):
    """Pick k by an inner cross-validation that splits the training items into groups."""
    items = np.array(sorted(df_train["slug"].unique()))
    rng.shuffle(items)
    groups = np.array_split(items, INNER_FOLDS)
    scores = {k: [] for k in K_CANDIDATES}
    for g in groups:
        tr = df_train[~df_train["slug"].isin(g)]
        va = df_train[df_train["slug"].isin(g)]
        model = KNNClassifier(k=max(K_CANDIDATES)).fit(tr[FEATURES].values, tr["stage"].values)
        idx, dist = model.neighbours(va[FEATURES].values, k=max(K_CANDIDATES))
        for k in K_CANDIDATES:
            pred, _ = model.vote(idx[:, :k], dist[:, :k])
            scores[k].append(macro_f1(va["stage"].values, pred))
    mean = {k: float(np.mean(v)) for k, v in scores.items()}
    return max(K_CANDIDATES, key=lambda k: (mean[k], -k)), mean


def leave_one_item_out(df):
    rng = np.random.default_rng(config.SEED)
    pred_rows, k_rows = [], []
    for slug in config.ITEMS:
        train = df[df["slug"] != slug]
        test = df[df["slug"] == slug]
        k, inner = choose_k(train, rng)
        k_rows.append({"held_out": slug, "k": k, "inner_macro_f1": round(inner[k], 4)})

        ours = KNNClassifier(k=k).fit(train[FEATURES].values, train["stage"].values)
        pred, conf = ours.predict_with_confidence(test[FEATURES].values)

        lib = KNeighborsClassifier(n_neighbors=k)
        lib.fit((train[FEATURES].values - ours.mean_) / ours.std_, train["stage"].values)
        lib_pred = lib.predict((test[FEATURES].values - ours.mean_) / ours.std_)

        out = test[["slug", "month", "stage"]].copy()
        out["knn"] = pred
        out["knn_confidence"] = conf
        out["sklearn_knn"] = lib_pred
        out["majority"] = majority_stage(train["stage"].values, len(test))
        out["slope_rule"] = slope_rule_stage(test[FEATURES].values)
        out["k"] = k
        pred_rows.append(out)
        print(f"  {slug:<20} k={k:<3} accuracy={accuracy_score(out['stage'], out['knn']):.2f}")
    return pd.concat(pred_rows, ignore_index=True), pd.DataFrame(k_rows)


def score_table(pred):
    rows = []
    for method in ["knn", "sklearn_knn", "slope_rule", "majority"]:
        y, p = pred["stage"], pred[method]
        row = {"method": method,
               "accuracy": accuracy_score(y, p),
               "macro_f1": macro_f1(y, p)}
        per = f1_score(y, p, labels=config.STAGES, average=None, zero_division=0)
        row.update({f"f1_{s}": v for s, v in zip(config.STAGES, per)})
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(config.STAGES)), config.STAGES, rotation=30)
    ax.set_yticks(range(len(config.STAGES)), config.STAGES)
    ax.set_xlabel("predicted stage")
    ax.set_ylabel("true stage (label)")
    for i in range(len(config.STAGES)):
        for j in range(len(config.STAGES)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center",
                    fontsize=8, color="white" if norm[i, j] > 0.5 else "black")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    df = pd.read_csv(os.path.join(config.PROCESSED_DIR, "features.csv"))
    print("Leave-one-item-out evaluation:")
    pred, ks = leave_one_item_out(df)

    os.makedirs(config.TABLES_DIR, exist_ok=True)
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    pred.to_csv(os.path.join(config.TABLES_DIR, "knn_predictions.csv"), index=False)
    ks.to_csv(os.path.join(config.TABLES_DIR, "knn_chosen_k.csv"), index=False)

    scores = score_table(pred)
    scores.to_csv(os.path.join(config.TABLES_DIR, "knn_scores.csv"), index=False)

    cm = confusion_matrix(pred["stage"], pred["knn"], labels=config.STAGES)
    pd.DataFrame(cm, index=config.STAGES, columns=config.STAGES).to_csv(
        os.path.join(config.TABLES_DIR, "knn_confusion.csv"))
    plot_confusion(cm, "Our k-NN, leave-one-item-out",
                   os.path.join(config.FIGURES_DIR, "confusion_knn.png"))
    cm_rule = confusion_matrix(pred["stage"], pred["slope_rule"], labels=config.STAGES)
    plot_confusion(cm_rule, "Slope-rule baseline",
                   os.path.join(config.FIGURES_DIR, "confusion_slope_rule.png"))

    same = (pred["knn"] == pred["sklearn_knn"]).mean()
    print("\nScores (all held-out months):")
    print(scores.to_string(index=False))
    print(f"\nOur k-NN agrees with scikit-learn's k-NN on {same:.1%} of predictions "
          "(differences come only from tie-breaking).")
    print("k chosen per fold:", ks["k"].value_counts().to_dict())


if __name__ == "__main__":
    main()
