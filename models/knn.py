"""K-Nearest Neighbors from scratch (NumPy)."""
from __future__ import annotations

import numpy as np


class KNNScratch:
    """KNN nhi phan dung khoang cach Euclid + bo phieu co trong so 1/d.

    Tham so:
        k       : so lang gieng
        weights : 'uniform' hoac 'distance' (mac dinh 'distance' de cho ra probability muot)
    """

    def __init__(self, k: int = 5, weights: str = "distance") -> None:
        if weights not in {"uniform", "distance"}:
            raise ValueError("weights chi nhan 'uniform' hoac 'distance'.")
        self.k = int(k)
        self.weights = weights

        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNScratch":
        self.X_train_ = np.asarray(X, dtype=np.float64)
        self.y_train_ = np.asarray(y, dtype=int).ravel()
        return self

    def _pairwise_distance(self, X: np.ndarray) -> np.ndarray:
        # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        x2 = np.sum(X * X, axis=1, keepdims=True)
        t2 = np.sum(self.X_train_ * self.X_train_, axis=1, keepdims=True).T
        d2 = x2 + t2 - 2.0 * X @ self.X_train_.T
        np.maximum(d2, 0.0, out=d2)
        return np.sqrt(d2)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.X_train_ is None:
            raise RuntimeError("Model chua duoc fit.")
        X = np.asarray(X, dtype=np.float64)
        d = self._pairwise_distance(X)

        k = min(self.k, d.shape[1])
        idx = np.argpartition(d, kth=k - 1, axis=1)[:, :k]
        neighbor_labels = self.y_train_[idx]

        if self.weights == "uniform":
            p_fake = neighbor_labels.mean(axis=1)
        else:
            rows = np.arange(d.shape[0])[:, None]
            nd = d[rows, idx]
            w = 1.0 / (nd + 1e-12)
            w_sum = w.sum(axis=1, keepdims=True)
            p_fake = (w * neighbor_labels).sum(axis=1, keepdims=True) / w_sum
            p_fake = p_fake.ravel()

        p_fake = np.clip(p_fake, 0.0, 1.0)
        return np.column_stack([1.0 - p_fake, p_fake])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
