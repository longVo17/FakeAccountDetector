"""Logistic Regression from scratch (NumPy, batch gradient descent)."""
from __future__ import annotations

import numpy as np


class LogisticRegressionScratch:
    """Binary Logistic Regression voi sigmoid + binary cross-entropy.

    Tham so:
        lr           : learning rate
        n_iter       : so vong lap gradient descent
        l2           : he so L2 regularization (mac dinh 0)
        tol          : nguong dung som theo |delta loss|
        random_state : seed cho khoi tao trong so
    """

    def __init__(
        self,
        lr: float = 0.05,
        n_iter: int = 1000,
        l2: float = 0.0,
        tol: float = 1e-6,
        random_state: int = 42,
    ) -> None:
        self.lr = float(lr)
        self.n_iter = int(n_iter)
        self.l2 = float(l2)
        self.tol = float(tol)
        self.random_state = int(random_state)

        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.loss_history_: list[float] = []

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        # Numerically-stable sigmoid
        out = np.empty_like(z, dtype=np.float64)
        pos = z >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        exp_z = np.exp(z[~pos])
        out[~pos] = exp_z / (1.0 + exp_z)
        return out

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionScratch":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        n_samples, n_features = X.shape

        rng = np.random.default_rng(self.random_state)
        self.weights = rng.normal(0.0, 0.01, size=n_features)
        self.bias = 0.0
        self.loss_history_ = []

        prev_loss = np.inf
        for _ in range(self.n_iter):
            z = X @ self.weights + self.bias
            p = self._sigmoid(z)

            error = p - y
            grad_w = (X.T @ error) / n_samples + self.l2 * self.weights
            grad_b = float(error.mean())

            self.weights -= self.lr * grad_w
            self.bias -= self.lr * grad_b

            eps = 1e-12
            loss = -np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
            if self.l2:
                loss += 0.5 * self.l2 * float(self.weights @ self.weights)
            self.loss_history_.append(float(loss))

            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Model chua duoc fit.")
        X = np.asarray(X, dtype=np.float64)
        p_fake = self._sigmoid(X @ self.weights + self.bias)
        return np.column_stack([1.0 - p_fake, p_fake])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)
