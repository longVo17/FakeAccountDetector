"""Decision Tree from scratch — CART binary classifier voi Gini, O(N log N) per split."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class _Node:
    feature: int = -1
    threshold: float = 0.0
    left: Optional["_Node"] = None
    right: Optional["_Node"] = None
    proba: Optional[np.ndarray] = None  # phan phoi lop tai leaf
    is_leaf: bool = False


class DecisionTreeScratch:
    """CART nhi phan voi Gini, danh gia nguong nhanh nho sap xep mot lan.

    Tham so:
        max_depth         : do sau toi da
        min_samples_split : so mau toi thieu de tach
        min_samples_leaf  : so mau toi thieu cho moi leaf
        max_features      : so feature ngau nhien xet tai moi split (None = tat ca)
        random_state      : seed cho random feature subset
    """

    def __init__(
        self,
        max_depth: int = 10,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | str | None = None,
        random_state: int = 42,
    ) -> None:
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.random_state = int(random_state)

        self.root_: Optional[_Node] = None
        self.classes_: Optional[np.ndarray] = None
        self.n_features_: int = 0
        self.feature_importances_: Optional[np.ndarray] = None
        self._rng: Optional[np.random.Generator] = None

    @property
    def _n_classes(self) -> int:
        return 0 if self.classes_ is None else len(self.classes_)

    def _resolve_max_features(self) -> int:
        if self.max_features is None:
            return self.n_features_
        if isinstance(self.max_features, str):
            if self.max_features == "sqrt":
                return max(1, int(np.sqrt(self.n_features_)))
            if self.max_features == "log2":
                return max(1, int(np.log2(self.n_features_)))
            raise ValueError(f"max_features='{self.max_features}' khong ho tro.")
        return max(1, int(self.max_features))

    def _class_counts(self, y_enc: np.ndarray) -> np.ndarray:
        return np.bincount(y_enc, minlength=self._n_classes).astype(np.float64)

    @staticmethod
    def _gini_from_counts(counts: np.ndarray, n: float) -> float:
        if n <= 0:
            return 0.0
        return 1.0 - float(np.sum((counts / n) ** 2))

    def _best_split(self, X: np.ndarray, y_enc: np.ndarray) -> tuple[int, float, float] | None:
        n_samples, _ = X.shape
        parent_counts = self._class_counts(y_enc)
        parent_gini = self._gini_from_counts(parent_counts, n_samples)
        if parent_gini == 0.0:
            return None

        k = self._resolve_max_features()
        feat_idx = self._rng.choice(self.n_features_, size=k, replace=False)

        best_gain = 0.0
        best_feat, best_thr = -1, 0.0

        for f in feat_idx:
            col = X[:, f]
            order = np.argsort(col, kind="mergesort")
            col_sorted = col[order]
            y_sorted = y_enc[order]

            # one-hot ma tran (n, C) cho running cumulative class counts
            onehot = np.zeros((n_samples, self._n_classes), dtype=np.int64)
            onehot[np.arange(n_samples), y_sorted] = 1
            cum = np.cumsum(onehot, axis=0).astype(np.float64)

            # diff giua hai mau lien tiep > 0 => co the cat
            diff_mask = col_sorted[1:] != col_sorted[:-1]
            cand = np.flatnonzero(diff_mask)  # vi tri i sao cho i + 1 la dau right
            if cand.size == 0:
                continue

            # phai dam bao min_samples_leaf o ca hai phia
            valid = (cand + 1 >= self.min_samples_leaf) & (
                n_samples - (cand + 1) >= self.min_samples_leaf
            )
            cand = cand[valid]
            if cand.size == 0:
                continue

            left_counts = cum[cand]
            right_counts = parent_counts - left_counts
            n_left = cand + 1
            n_right = n_samples - n_left

            # tinh gini cho moi candidate vector hoa
            g_left = 1.0 - np.sum((left_counts / n_left[:, None]) ** 2, axis=1)
            g_right = 1.0 - np.sum((right_counts / n_right[:, None]) ** 2, axis=1)
            child_gini = (n_left * g_left + n_right * g_right) / n_samples
            gain_vec = parent_gini - child_gini

            j = int(np.argmax(gain_vec))
            gain = float(gain_vec[j])
            if gain > best_gain:
                best_gain = gain
                i = int(cand[j])
                best_feat = int(f)
                best_thr = 0.5 * (col_sorted[i] + col_sorted[i + 1])

        if best_feat == -1:
            return None
        return best_feat, best_thr, best_gain

    def _leaf_proba(self, y_enc: np.ndarray) -> np.ndarray:
        proba = self._class_counts(y_enc)
        total = proba.sum()
        if total > 0:
            proba /= total
        return proba

    def _build(self, X: np.ndarray, y_enc: np.ndarray, depth: int) -> _Node:
        n_samples = len(y_enc)
        if (
            depth >= self.max_depth
            or n_samples < self.min_samples_split
            or np.unique(y_enc).size == 1
        ):
            return _Node(proba=self._leaf_proba(y_enc), is_leaf=True)

        split = self._best_split(X, y_enc)
        if split is None:
            return _Node(proba=self._leaf_proba(y_enc), is_leaf=True)

        feat, thr, gain = split
        left_mask = X[:, feat] <= thr

        self.feature_importances_[feat] += gain * n_samples
        left = self._build(X[left_mask], y_enc[left_mask], depth + 1)
        right = self._build(X[~left_mask], y_enc[~left_mask], depth + 1)
        return _Node(feature=feat, threshold=thr, left=left, right=right)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeScratch":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=int).ravel()
        self.classes_ = np.unique(y)
        self.n_features_ = X.shape[1]
        self.feature_importances_ = np.zeros(self.n_features_, dtype=np.float64)
        self._rng = np.random.default_rng(self.random_state)

        # encode y theo chi so lop de phuc vu bincount/cumsum
        class_to_idx = {c: i for i, c in enumerate(self.classes_.tolist())}
        y_enc = np.fromiter((class_to_idx[v] for v in y.tolist()), dtype=np.int64, count=len(y))

        self.root_ = self._build(X, y_enc, depth=0)

        s = self.feature_importances_.sum()
        if s > 0:
            self.feature_importances_ /= s
        return self

    def _traverse(self, x: np.ndarray) -> np.ndarray:
        node = self.root_
        while not node.is_leaf:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.proba

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.root_ is None:
            raise RuntimeError("Model chua duoc fit.")
        X = np.asarray(X, dtype=np.float64)
        out = np.zeros((X.shape[0], self._n_classes), dtype=np.float64)
        for i, x in enumerate(X):
            out[i] = self._traverse(x)
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)].astype(int)
