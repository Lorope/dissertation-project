from catboost import CatBoostClassifier
from collections.abc import Sequence
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from typing import Any, Self


class CatBoostDataFrameClassifier(ClassifierMixin, BaseEstimator):
    """Wraps CatBoostClassifier so cat_features is inferred from the DataFrame
    at fit time, letting it drop into a Pipeline after the binner step."""

    def __init__(self, **catboost_params: Any) -> None:
        self.catboost_params = catboost_params

    def fit(self, X: pd.DataFrame, y: Sequence[object]) -> Self:
        self.cat_features_ = X.select_dtypes(exclude="number").columns.tolist()
        self.model_ = CatBoostClassifier(**self.catboost_params)
        self.model_.fit(X, y, cat_features=self.cat_features_)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "model_")
        return np.asarray(self.model_.predict(X)).ravel()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "model_")
        return self.model_.predict_proba(X)  # type: ignore[no-any-return]
