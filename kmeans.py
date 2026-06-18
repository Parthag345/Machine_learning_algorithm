"""
K-Means clustering implemented from scratch using Lloyd's algorithm:

    1. Initialize k centroids (here, by sampling k existing data points).
    2. Assign each point to its nearest centroid.
    3. Recompute each centroid as the mean of points assigned to it.
    4. Repeat steps 2-3 until centroids stop moving (or max_iters is hit).

Random initialization can land Lloyd's algorithm in a poor local optimum,
so -- mirroring what scikit-learn does internally -- this implementation
runs the whole process `n_init` times from different random starts and
keeps the result with the lowest inertia (sum of squared distances to
each point's assigned centroid).
"""

import numpy as np

from utils import euclidean_distance


class KMeans:
    """
    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters to form.
    max_iters : int, default=300
        Maximum number of Lloyd's algorithm iterations per run.
    tol : float, default=1e-4
        Convergence threshold based on total centroid movement.
    n_init : int, default=10
        Number of independent random-seeded runs; the run with the
        lowest inertia is kept.
    random_state : int or None
        Seed for centroid initialization.
    """

    def __init__(self, n_clusters=3, max_iters=300, tol=1e-4, n_init=10, random_state=None):
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.tol = tol
        self.n_init = n_init
        self.random_state = random_state
        self.centroids = None
        self.labels_ = None
        self.inertia_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)

        best_centroids, best_labels, best_inertia = None, None, np.inf

        for _ in range(self.n_init):
            centroids = self._init_centroids(X, rng)

            for _ in range(self.max_iters):
                labels = self._assign_clusters(X, centroids)
                new_centroids = np.array([
                    X[labels == k].mean(axis=0) if np.any(labels == k) else centroids[k]
                    for k in range(self.n_clusters)
                ])

                shift = np.linalg.norm(new_centroids - centroids)
                centroids = new_centroids
                if shift < self.tol:
                    break

            labels = self._assign_clusters(X, centroids)
            inertia = self._inertia(X, labels, centroids)

            if inertia < best_inertia:
                best_centroids, best_labels, best_inertia = centroids, labels, inertia

        self.centroids = best_centroids
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return self._assign_clusters(X, self.centroids)

    def _init_centroids(self, X, rng):
        """Forgy initialization: pick n_clusters distinct data points at random."""
        random_idx = rng.choice(X.shape[0], self.n_clusters, replace=False)
        return X[random_idx].copy()

    @staticmethod
    def _assign_clusters(X, centroids):
        distances = np.array([
            [euclidean_distance(x, c) for c in centroids] for x in X
        ])
        return np.argmin(distances, axis=1)

    @staticmethod
    def _inertia(X, labels, centroids):
        """Sum of squared distances from each point to its assigned centroid."""
        return sum(
            np.sum((X[labels == k] - centroids[k]) ** 2)
            for k in range(len(centroids))
        )


if __name__ == "__main__":
    # Three well-separated blobs -> centroids should land near (0,0), (5,5), (0,5).
    rng = np.random.default_rng(1)
    cluster_a = rng.normal(loc=(0, 0), scale=0.6, size=(50, 2))
    cluster_b = rng.normal(loc=(5, 5), scale=0.6, size=(50, 2))
    cluster_c = rng.normal(loc=(0, 5), scale=0.6, size=(50, 2))
    X = np.vstack([cluster_a, cluster_b, cluster_c])

    model = KMeans(n_clusters=3, n_init=10, random_state=1)
    model.fit(X)

    print("Final centroids:")
    print(model.centroids)
    print(f"Cluster sizes: {np.bincount(model.labels_)}")
    print(f"Inertia: {model.inertia_:.2f}")
