"""
models/ — 6 thuat toan Machine Learning viet from-scratch bang NumPy.

Tat ca model deu cung cap API:
    fit(X, y) -> self
    predict(X) -> np.ndarray (n,)        nhan {0, 1}
    predict_proba(X) -> np.ndarray (n, 2) cot 1 la xac suat fake
"""

from .logistic_regression import LogisticRegressionScratch
from .knn import KNNScratch
from .naive_bayes import GaussianNBScratch
from .decision_tree import DecisionTreeScratch
from .random_forest import RandomForestScratch
from .svm import SVMScratch

__all__ = [
    "LogisticRegressionScratch",
    "KNNScratch",
    "GaussianNBScratch",
    "DecisionTreeScratch",
    "RandomForestScratch",
    "SVMScratch",
]
