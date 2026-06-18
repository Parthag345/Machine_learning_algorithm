"""
Linear Regression implemented from scratch using batch gradient descent.

Supports simple and multiple linear regression with optional L2 (ridge)
regularization. No scikit-learn involved -- just numpy and the gradient
descent update rule:

    w := w - lr * dL/dw
    b := b - lr * dL/db

where L is mean squared error (plus an L2 penalty term).
"""

import numpy as np


class LinearRegression:
    """
    Ordinary Least Squares Linear Regression trained via gradient descent.

    Parameters
    ----------
    learning_rate : float, default=0.01
        Step size used to update weights at each iteration.
    n_iters : int, default=1000
        Number of gradient descent iterations.
    l2_penalty : float, default=0.0
        Strength of L2 (ridge) regularization. 0 disables it.
    fit_intercept : bool, default=True
        Whether to learn a bias term.
    """

    def __init__(self, learning_rate=0.01, n_iters=1000, l2_penalty=0.0, fit_intercept=True):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.l2_penalty = l2_penalty
        self.fit_intercept = fit_intercept
        self.weights = None
        self.bias = 0.0
        self.history = []  # loss recorded at every iteration, handy for diagnostics

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.n_iters):
            y_pred = X @ self.weights + self.bias
            error = y_pred - y

            dw = (X.T @ error) / n_samples + (self.l2_penalty * self.weights) / n_samples
            db = np.sum(error) / n_samples if self.fit_intercept else 0.0

            self.weights -= self.learning_rate * dw
            if self.fit_intercept:
                self.bias -= self.learning_rate * db

            loss = np.mean(error ** 2) + self.l2_penalty * np.sum(self.weights ** 2) / n_samples
            self.history.append(loss)

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.weights + self.bias


if __name__ == "__main__":
    from utils import train_test_split, mean_squared_error, r2_score

    # Synthetic data: y = 3.5x - 2 + noise
    rng = np.random.default_rng(42)
    X = rng.uniform(-5, 5, size=(200, 1))
    y = 3.5 * X[:, 0] - 2 + rng.normal(0, 1, size=200)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression(learning_rate=0.05, n_iters=2000)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    print(f"Learned weight: {model.weights[0]:.3f} (true: 3.5)")
    print(f"Learned bias:   {model.bias:.3f} (true: -2.0)")
    print(f"MSE: {mean_squared_error(y_test, preds):.3f}")
    print(f"R^2: {r2_score(y_test, preds):.3f}")
