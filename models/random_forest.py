"""Random Forest from scratch — bagging tren DecisionTreeScratch."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .decision_tree import DecisionTreeScratch


class RandomForestScratch:
    """Random Forest cho phan loai nhi phan.

    Tham so:
        n_estimators       : so cay
        max_depth          : do sau toi da cua moi cay
        min_samples_split  : so mau toi thieu de tach
        min_samples_leaf   : so mau toi thieu cho leaf
        max_features       : so feature ngau nhien moi split (mac dinh 'sqrt')
        bootstrap          : co lay mau co hoan lai cho moi cay khong
        random_state       : seed
    """

    def __init__(
        self,
        n_estimators: int = 60,
        max_depth: int = 10,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | str = "sqrt",
        bootstrap: bool = True,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.bootstrap = bool(bootstrap)
        self.random_state = int(random_state)

        self.trees_: list[DecisionTreeScratch] = []
        self.classes_: Optional[np.ndarray] = None
        self.feature_importances_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestScratch":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=int).ravel()
        n_samples, n_features = X.shape

        self.classes_ = np.unique(y)
        self.trees_ = []
        importances = np.zeros(n_features, dtype=np.float64)

        rng = np.random.default_rng(self.random_state)
        for t in range(self.n_estimators):
            if self.bootstrap:
                idx = rng.integers(0, n_samples, size=n_samples)
                Xt, yt = X[idx], y[idx]
            else:
                Xt, yt = X, y

            seed = int(rng.integers(0, 2**31 - 1))
            tree = DecisionTreeScratch(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=seed,
            )
            tree.fit(Xt, yt)
            self.trees_.append(tree)
            importances += tree.feature_importances_

        if self.n_estimators:
            importances /= self.n_estimators
        self.feature_importances_ = importances
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.trees_:
            raise RuntimeError("Model chua duoc fit.")
        X = np.asarray(X, dtype=np.float64)
        proba = np.zeros((X.shape[0], len(self.classes_)), dtype=np.float64)
        for tree in self.trees_:
            proba += tree.predict_proba(X)
        proba /= len(self.trees_)
        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)].astype(int)
