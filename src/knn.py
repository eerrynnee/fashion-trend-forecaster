"""k-nearest-neighbours classifier, written with numpy only (the core technique).

How it works:
  fit(X, y)   remember the training rows, and the mean and standard deviation of
              each feature so every feature is put on the same scale (z-scores).
  predict(X)  for each new row, measure the Euclidean distance to every training
              row, take the k closest, and let them vote. The stage with the most
              votes wins; its share of the votes is the confidence.
  Ties        if two stages get the same number of votes, the stage whose
              neighbours are closer in total wins.
"""
import numpy as np


class KNNClassifier:
    def __init__(self, k=5):
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = k

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.std_ = np.where(std > 0, std, 1.0)        # a constant feature is left unscaled
        self.X_ = (X - self.mean_) / self.std_
        self.y_ = np.asarray(y)
        self.classes_ = np.unique(self.y_)
        return self

    def _scale(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) / self.std_

    def neighbours(self, X, k=None, chunk=2000):
        """Indices and distances of the k nearest training rows for each row of X,
        sorted nearest first. Works in chunks so memory stays small."""
        k = min(k or self.k, len(self.X_))
        Z = self._scale(X)
        idx_out, dist_out = [], []
        train_sq = (self.X_ ** 2).sum(axis=1)
        for start in range(0, len(Z), chunk):
            z = Z[start:start + chunk]
            # squared distance = |a|^2 + |b|^2 - 2 a.b  (fast matrix form)
            d2 = (z ** 2).sum(axis=1)[:, None] + train_sq[None, :] - 2 * z @ self.X_.T
            d2 = np.maximum(d2, 0.0)
            part = np.argpartition(d2, k - 1, axis=1)[:, :k]
            part_d = np.take_along_axis(d2, part, axis=1)
            order = np.argsort(part_d, axis=1)
            idx_out.append(np.take_along_axis(part, order, axis=1))
            dist_out.append(np.sqrt(np.take_along_axis(part_d, order, axis=1)))
        return np.vstack(idx_out), np.vstack(dist_out)

    def vote(self, idx, dist):
        """Turn neighbour indices/distances into (predicted stage, confidence) per row."""
        labels = self.y_[idx]
        preds, confs = [], []
        for row_labels, row_dist in zip(labels, dist):
            counts = {c: 0 for c in self.classes_}
            closeness = {c: 0.0 for c in self.classes_}
            for lab, d in zip(row_labels, row_dist):
                counts[lab] += 1
                closeness[lab] += d
            best = max(self.classes_, key=lambda c: (counts[c], -closeness[c]))
            preds.append(best)
            confs.append(counts[best] / len(row_labels))
        return np.array(preds), np.array(confs)

    def predict_with_confidence(self, X):
        idx, dist = self.neighbours(X)
        return self.vote(idx, dist)

    def predict(self, X):
        return self.predict_with_confidence(X)[0]

    def predict_proba(self, X):
        """Share of the k neighbours voting for each class (columns = self.classes_)."""
        idx, _ = self.neighbours(X)
        labels = self.y_[idx]
        return np.stack([(labels == c).mean(axis=1) for c in self.classes_], axis=1)
