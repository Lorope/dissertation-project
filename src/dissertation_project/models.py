from collections.abc import Sequence
from typing import Any, ClassVar, Self

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from rulefit import RuleFit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


class _KwargsParamsMixin:
    """
    Makes ``**kwargs``-collected settings visible to scikit-learn.

    ``BaseEstimator.get_params`` reads ``__init__``'s signature and skips
    ``VAR_KEYWORD`` outright, so a wrapper that gathers its settings into
    ``**kwargs`` reports no params at all — and ``clone()`` (used by
    ``cross_validate``, ``GridSearchCV``, ...) rebuilds it with none of them,
    silently falling back to the wrapped library's defaults. Routing
    get/set through the collected dict keeps them.
    """

    #: Name of the attribute holding the collected kwargs.
    _params_attr: ClassVar[str]

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return dict(getattr(self, self._params_attr))

    def set_params(self, **params: Any) -> Self:
        getattr(self, self._params_attr).update(params)
        return self


class CatBoostDataFrameClassifier(_KwargsParamsMixin, ClassifierMixin, BaseEstimator):
    """Wraps CatBoostClassifier so cat_features is inferred from the DataFrame
    at fit time, letting it drop into a Pipeline after the binner step."""

    _params_attr = "catboost_params"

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


class RuleFitDataFrameClassifier(_KwargsParamsMixin, ClassifierMixin, BaseEstimator):
    """
    Wraps RuleFit, which indexes X positionally (``X[:, i]``) and so needs a
    numpy array rather than the DataFrame the pipeline hands it. Column names
    are forwarded as RuleFit's ``feature_names`` so the induced rules stay
    readable instead of referring to ``feature_0``, ``feature_1``, ..."""

    _params_attr = "rulefit_params"

    def __init__(self, **rulefit_params: Any) -> None:
        rulefit_params["rfmode"] = "classify"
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
