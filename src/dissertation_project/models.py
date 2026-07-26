from catboost import CatBoostClassifier
from collections.abc import Sequence
import numpy as np
import pandas as pd
from rulefit import RuleFit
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


class RuleFitDataFrameClassifier(ClassifierMixin, BaseEstimator):
    """Wraps RuleFit, which indexes X positionally (``X[:, i]``) and so needs a
    numpy array rather than the DataFrame the pipeline hands it. Column names
    are forwarded as RuleFit's ``feature_names`` so the induced rules stay
    readable instead of referring to ``feature_0``, ``feature_1``, ..."""

    def __init__(self, **rulefit_params: Any) -> None:
        self.rulefit_params = rulefit_params

    def fit(self, X: pd.DataFrame, y: Sequence[object]) -> Self:
        self.feature_names_in_ = X.columns.to_list()
        self.model_ = RuleFit(**self.rulefit_params)
        self.model_.fit(
            X.to_numpy(), np.asarray(y), feature_names=self.feature_names_in_
        )
        # RuleFit delegates the final fit to LassoCV/LogisticRegressionCV,
        # which is what actually knows the label encoding.
        self.classes_ = self.model_.lscv.classes_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "model_")
        # Reorder to the fit-time layout: indexing is positional from here on.
        return np.asarray(self.model_.predict(X[self.feature_names_in_].to_numpy()))

    def get_rules(self, exclude_zero_coef: bool = True) -> pd.DataFrame:
        """The induced rules and their coefficients, most important first."""
        check_is_fitted(self, "model_")
        # Always ask for the unfiltered frame: RuleFit's own exclude_zero_coef
        # path uses .ix[], which pandas removed in 1.0.
        rules = self.model_.get_rules(exclude_zero_coef=False)
        if exclude_zero_coef:
            rules = rules[rules["coef"] != 0]
        return rules.sort_values("importance", ascending=False)  # type: ignore[no-any-return]
