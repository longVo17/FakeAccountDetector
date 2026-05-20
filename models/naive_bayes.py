"""Gaussian Naive Bayes from scratch (NumPy)."""
from __future__ import annotations

import numpy as np


class GaussianNBScratch:
    """Gaussian Naive Bayes cho bai toan phan loai nhi phan / da lop.

    Tham so:
        var_smoothing : he so them vao phuong sai de tranh chia 0
    """

    def __init__(self, var_smoothing: float = 1e-9) -> None:
        self.var_smoothing = float(var_smoothing)

        self.classes_: np.ndarray | None = None
        self.priors_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.vars_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNBScratch":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=int).ravel()

        self.classes_ = np.unique(y)
        n_classes, n_features = len(self.classes_), X.shape[1]

        self.means_ = np.zeros((n_classes, n_features), dtype=np.float64)
        self.vars_ = np.zeros((n_classes, n_features), dtype=np.float64)
        self.priors_ = np.zeros(n_classes, dtype=np.float64)

        global_eps = self.var_smoothing * X.var(axis=0).max() if X.size else self.var_smoothing
        for i, c in enumerate(self.classes_):
            Xc = X[y == c]
            self.means_[i] = Xc.mean(axis=0)
            self.vars_[i] = Xc.var(axis=0) + global_eps
            self.priors_[i] = len(Xc) / len(X)
        return self

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        jll = np.empty((X.shape[0], len(self.classes_)), dtype=np.float64)
        for i in range(len(self.classes_)):
            mean, var = self.means_[i], self.vars_[i]
            log_prior = np.log(self.priors_[i] + 1e-12)
            n_ij = -0.5 * np.sum(np.log(2.0 * np.pi * var))
            n_ij -= 0.5 * np.sum(((X - mean) ** 2) / var, axis=1)
            jll[:, i] = log_prior + n_ij
        return jll

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Model chua duoc fit.")
        X = np.asarray(X, dtype=np.float64)
        jll = self._joint_log_likelihood(X)
        jll -= jll.max(axis=1, keepdims=True)
        proba = np.exp(jll)
        proba /= proba.sum(axis=1, keepdims=True)
        if proba.shape[1] == 1:
            proba = np.column_stack([1.0 - proba, proba])
        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        jll = self._joint_log_likelihood(np.asarray(X, dtype=np.float64))
        return self.classes_[np.argmax(jll, axis=1)].astype(int)
