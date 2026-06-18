"""
Shared helper functions used across the from-scratch ML implementations:
data splitting, feature scaling, distance metrics, and evaluation scores.

Keeping these in one place means linear_regression.py, knn.py, and
kmeans.py don't each reinvent train/test splitting or distance math.
"""

import numpy as np


def train_test_split(X, y, test_size=0.2, random_state=None):
    """Shuffle and split X, y into train/test sets.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
    y : array-like, shape (n_samples,)
    test_size : float, default=0.2
        Fraction of samples to hold out for the test set.
    random_state : int or None
        Seed for reproducible shuffling.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    n_samples = X.shape[0]

    rng = np.random.default_rng(random_state)
    indices = rng.permutation(n_samples)
    split_point = int(n_samples * (1 - test_size))

    train_idx, test_idx = indices[:split_point], indices[split_point:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


class StandardScaler:
    """Standardizes features by removing the mean and scaling to unit variance."""

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0  # avoid divide-by-zero on constant columns
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def euclidean_distance(a, b):
    """Euclidean distance between two 1-D vectors."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.sqrt(np.sum((a - b) ** 2))


def mean_squared_error(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return np.mean((y_true - y_pred) ** 2)


def r2_score(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot != 0 else 0.0


def accuracy_score(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return np.mean(y_true == y_pred)
