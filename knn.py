"""
K-Nearest Neighbors implemented from scratch.

Includes a classifier (majority vote among the k closest training points)
and a regressor (mean of the k closest training points' targets), sharing
the same distance-based lookup logic. There's no training phase beyond
storing the data -- all the work happens at prediction time.
"""

from collections import Counter

import numpy as np

from utils import euclidean_distance


class _BaseKNN:
    """Shared logic for finding the k nearest neighbors of a point."""

    def __init__(self, k=5):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y)
        return self

    def _neighbors(self, x):
        distances = [euclidean_distance(x, x_train) for x_train in self.X_train]
        k_indices = np.argsort(distances)[: self.k]
        return self.y_train[k_indices]


class KNNClassifier(_BaseKNN):
    """Classifies a point by majority vote among its k nearest neighbors."""

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(x) for x in X])

    def _predict_one(self, x):
        neighbor_labels = self._neighbors(x)
        most_common = Counter(neighbor_labels).most_common(1)
        return most_common[0][0]


class KNNRegressor(_BaseKNN):
    """Predicts a point's value as the mean of its k nearest neighbors."""

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._neighbors(x).mean() for x in X])


if __name__ == "__main__":
    from utils import accuracy_score, train_test_split

    # Two well-separated Gaussian blobs -> easy classification sanity check.
    rng = np.random.default_rng(0)
    class_0 = rng.normal(loc=(-2, -2), scale=1.0, size=(50, 2))
    class_1 = rng.normal(loc=(2, 2), scale=1.0, size=(50, 2))
    X = np.vstack([class_0, class_1])
    y = np.array([0] * 50 + [1] * 50)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

    clf = KNNClassifier(k=5)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)

    print(f"KNNClassifier accuracy: {accuracy_score(y_test, preds):.3f}")
