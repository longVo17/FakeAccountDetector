"""Linear SVM from scratch — hinge loss + sub-gradient descent."""
from __future__ import annotations

import numpy as np


class SVMScratch:
    """Linear Support Vector Machine huan luyen bang sub-gradient descent.

    Loss = 0.5 * lambda * ||w||^2 + max(0, 1 - y_signed * (x.w + b))

    Tham so:
        lr           : learning rate
        lambda_param : he so L2 regularization
        n_iter       : so epoch
        random_state : seed cho khoi tao
    """

    def __init__(
        self,
        lr: float = 0.001,
        lambda_param: float = 0.01,
        n_iter: int = 1000,
        random_state: int = 42,
    ) -> None:
        self.lr = float(lr)
        self.lambda_param = float(lambda_param)
        self.n_iter = int(n_iter)
        self.random_state = int(random_state)

        self.weights: np.ndarray | None = None
        self.bias: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SVMScratch":
        X = np.asarray(X, dtype=np.float64)
        y_signed = np.where(np.asarray(y).ravel() <= 0, -1.0, 1.0)

        n_samples, n_features = X.shape
        rng = np.random.default_rng(self.random_state)
        self.weights = rng.normal(0.0, 0.01, size=n_features)
        self.bias = 0.0

        for _ in range(self.n_iter):
            margins = y_signed * (X @ self.weights + self.bias)
            mask = margins < 1.0  # cac mau vi pham margin

            grad_w = self.lambda_param * self.weights
            grad_b = 0.0
            if mask.any():
                grad_w -= (X[mask] * y_signed[mask, None]).sum(axis=0) / n_samples
                grad_b -= float(y_signed[mask].sum()) / n_samples

            self.weights -= self.lr * grad_w
            self.bias -= self.lr * grad_b
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Model chua duoc fit.")
        return np.asarray(X, dtype=np.float64) @ self.weights + self.bias

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # Su dung sigmoid lam Platt-like calibration de tao xac suat muot cho ROC/PR.
        margin = self.decision_function(X)
        p_fake = 1.0 / (1.0 + np.exp(-margin))
        return np.column_stack([1.0 - p_fake, p_fake])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) >= 0).astype(int)
