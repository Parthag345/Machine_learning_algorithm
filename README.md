# Machine Learning Algorithms From Scratch

A small collection of classic ML algorithms implemented with nothing but
NumPy — no scikit-learn, no black boxes. The point isn't to outperform
sklearn (it won't); it's to show the math and the mechanics underneath
the `.fit()` / `.predict()` API that's usually taken for granted.

Each algorithm follows the same pattern you'd expect from a library: a
class with `fit` and `predict` methods, written so the gradient descent
update rule, the distance calculation, or the centroid recomputation is
plainly visible rather than hidden behind a single library call.

## What's inside

| File | Algorithm | Core idea |
|---|---|---|
| `linear_regression.py` | Linear Regression | Batch gradient descent minimizing mean squared error, with optional L2 (ridge) regularization |
| `knn.py` | K-Nearest Neighbors | Classification by majority vote / regression by averaging over the k closest training points |
| `kmeans.py` | K-Means Clustering | Lloyd's algorithm (assign → recompute centroids → repeat), with multiple random restarts to avoid bad local optima |
| `utils.py` | Shared helpers | `train_test_split`, `StandardScaler`, distance/error/accuracy metrics used by the algorithms above |

## Why implement these from scratch?

Calling `LinearRegression().fit(X, y)` from a library doesn't require
knowing what's happening inside it. Building these by hand forces
engagement with the actual mechanics: how gradient descent converges,
why K-Means is sensitive to initialization, how a distance metric turns
into a classification decision. That understanding is the point of this
repo — not the implementations themselves, which are intentionally
simple.

## Getting started

```bash
git clone https://github.com/<your-username>/machine-learning-algorithms-from-scratch.git
cd machine-learning-algorithms-from-scratch
pip install -r requirements.txt
```

Each file is runnable on its own and includes a small demo using
synthetic data:

```bash
python linear_regression.py
python knn.py
python kmeans.py
```

## Algorithm notes

**Linear Regression** learns weights `w` and a bias `b` by repeatedly
nudging them in the direction that reduces mean squared error:

```
y_pred = X @ w + b
w := w - lr * dMSE/dw
b := b - lr * dMSE/db
```

An optional `l2_penalty` parameter adds ridge regularization, shrinking
the weights to reduce overfitting.

**K-Nearest Neighbors** has no real training step — `fit` just stores
the data. At prediction time, it computes the Euclidean distance from a
new point to every training point, takes the `k` closest, and either
returns their majority class (`KNNClassifier`) or their average value
(`KNNRegressor`).

**K-Means** alternates between two steps until centroids stop moving:
assign every point to its nearest centroid, then move each centroid to
the mean of the points assigned to it. Because the result depends on
where the centroids start, this implementation runs the whole process
several times (`n_init`) from different random starting points and
keeps the lowest-inertia result, the same strategy scikit-learn uses
internally.

## Possible extensions

- Add a `LogisticRegression` implementation using gradient descent on
  the binary cross-entropy loss.
- Add k-means++ initialization as an alternative to random restarts.
- Add a `DecisionTree` built on recursive Gini/entropy splits.
- Vectorize the KNN distance computation to avoid the per-point Python
  loop.

## License

MIT — use this however you'd like.
