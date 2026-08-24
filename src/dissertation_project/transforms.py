from collections.abc import Sequence
from typing import Any, Self

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from optbinning import BinningProcess
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted


class FeatureSetSelector(TransformerMixin, BaseEstimator):
    """
    Keeps or drops whole feature blocks: radiomics and clinical.

    Belongs at the beginning of a Pipeline so that "radiomics only" / "clinical
    only" is part of the estimator rather than something done to X beforehand.

    Args:
        use_radiomics: Whether to keep the radiomics block. Default=True
        use_clinical: Whether to keep the clinical block. Default=True
        radiomics_cols: Radiomics column names. If None, columns whose name
            contains "original" (the PyRadiomics prefix).
        clinical_cols: Clinical column names. If None, every column that isn't
            radiomics. Names absent from X are ignored.
    """

    def __init__(
        self,
        use_radiomics: bool = True,
        use_clinical: bool = True,
        radiomics_cols: Sequence[str] | None = None,
        clinical_cols: Sequence[str] | None = None,
    ) -> None:
        self.use_radiomics = use_radiomics
        self.use_clinical = use_clinical
        self.radiomics_cols = radiomics_cols
        self.clinical_cols = clinical_cols

    def fit(self, X: pd.DataFrame, y: ArrayLike | None = None) -> Self:
        X = self._validate_df(X)
        if not (self.use_radiomics or self.use_clinical):
            raise ValueError(
                "use_radiomics and use_clinical are both False: no features left."
            )

        if self.radiomics_cols is not None:
            radiomics = {c for c in self.radiomics_cols if c in X.columns}
        else:
            radiomics = {c for c in X.columns if "original" in c}

        if self.clinical_cols is not None:
            clinical = {c for c in self.clinical_cols if c in X.columns}
        else:
            clinical = set(X.columns) - radiomics

        features_to_drop = set()
        if not self.use_radiomics:
            features_to_drop |= radiomics
        if not self.use_clinical:
            features_to_drop |= clinical

        self.features_to_drop_ = sorted(features_to_drop)
        self.features_to_keep_ = [c for c in X.columns if c not in features_to_drop]
        if not self.features_to_keep_:
            raise ValueError("FeatureSetSelector dropped every column.")

        self.feature_names_in_ = X.columns.to_list()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "features_to_keep_")
        X = self._validate_df(X)
        return X[self.features_to_keep_]

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> Sequence[str]:
        check_is_fitted(self, "features_to_keep_")
        return self.features_to_keep_

    @staticmethod
    def _validate_df(X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureSetSelector requires a pandas DataFrame as input.")
        return X


class RobustCOVThreshold(TransformerMixin, BaseEstimator):
    """
    Drops features with low robust coefficient of variation
    (IQR / |median|), based on https://arxiv.org/abs/1907.01110

    Args:
        threshold: Features with iqr_ratio <= threshold are dropped. Default=0.1
        verbose: Whether to print how many features were dropped. Default=True
    """

    def __init__(self, threshold: float = 0.1, verbose: bool = True):
        self.threshold = threshold
        self.verbose = verbose

    def fit(self, X: pd.DataFrame, y: ArrayLike | None = None) -> Self:
        X = self._validate_df(X)
        numerical_columns = X.select_dtypes(include=np.number).columns
        X_numerical = X[numerical_columns]

        lower_q, upper_q = 0.25, 0.75
        iqr = X_numerical.quantile(upper_q) - X_numerical.quantile(lower_q)
        iqr_ratio = iqr / X_numerical.median().abs()

        self.iqr_ratio_ = iqr_ratio
        numerical_features_to_keep = iqr_ratio[
            iqr_ratio > self.threshold
        ].index.to_list()

        self.features_to_drop_ = X_numerical.columns.difference(
            numerical_features_to_keep
        ).to_list()

        self.features_to_keep_ = [
            c for c in X.columns if c not in set(self.features_to_drop_)
        ]
        self.feature_names_in_ = X.columns.to_list()
        # self.features_to_keep_ = categorical_colums.to_list() + iqr_ratio[iqr_ratio > self.threshold].index.to_list()
        # self.features_to_drop_ = X_numerical.columns.difference(self.features_to_keep_).to_list()

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "features_to_keep_")
        X = self._validate_df(X)

        if self.verbose:
            print(f"Dropped {len(self.features_to_drop_)} highly invariant features.")

        return X[self.features_to_keep_]

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> Sequence[str]:
        check_is_fitted(self, "features_to_keep_")
        return self.features_to_keep_

    @staticmethod
    def _validate_df(X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("RobustCOVThreshold requires a pandas DataFrame as input.")
        return X


class HighCorrelationFilter(TransformerMixin, BaseEstimator):
    """
    Drops highly (Spearman) correlated features, keeping one representative
    per correlated group based on a score_map (lower score = kept).

    Args:
        threshold: Absolute Spearman correlation at/above which two features are
            considered "highly correlated". Default=0.90
        columns: List of column names to check for correlation. If None, selects all
            numerical columns.
        score_map: Maps feature name -> rank score used to break ties within a
            correlated group (the feature with the lowest score is kept).
            If None, defaults to column order at fit time (earlier columns win).
        verbose: Whether to print diagnostics. Default=True
    """

    def __init__(
        self,
        threshold: float = 0.90,
        columns: list[str] | None = None,
        score_map: dict[str, int] | None = None,
        verbose: bool = True,
    ) -> None:
        self.threshold = threshold
        self.columns = columns
        self.score_map = score_map
        self.verbose = verbose

    def fit(self, X: pd.DataFrame, y: ArrayLike | None = None) -> Self:
        X = self._validate_df(X)
        if self.columns is not None:
            columns = [c for c in self.columns if c in X.columns]
        else:
            columns = X.select_dtypes(include=np.number).columns.to_list()

        score_map = self.score_map
        if score_map is None:
            score_map = {col: i for i, col in enumerate(columns)}
        else:
            missing = set(columns) - set(score_map)
            if missing:
                raise ValueError(f"score_map is missing entries for: {missing}")

        X_numerical = X[columns]

        # Spearman doesn't assume features are normalised
        corr_matrix = X_numerical.corr(method="spearman").abs()
        # Make the diagonal 0 (so features don't show as correlating with each other)
        corr_matrix = corr_matrix.mask(np.eye(corr_matrix.shape[0], dtype=bool))

        # Collect all features which are highly correlated with at least one other feature
        correlated_features = [
            col
            for col in corr_matrix.columns
            if any(corr_matrix[col] >= self.threshold)
        ]

        features_to_drop = []
        for col in correlated_features:
            # Get all features correlated with the current feature
            corr_group = corr_matrix.index[corr_matrix[col] >= self.threshold].tolist()
            corr_group = [col] + corr_group
            drop = self._break_ties(corr_group, score_map)
            features_to_drop.extend(drop)

        self.features_to_drop_ = sorted(set(features_to_drop))
        drop_set = set(self.features_to_drop_)
        self.features_to_keep_ = [c for c in X.columns if c not in drop_set]

        self.corr_matrix_ = corr_matrix
        self.score_map_ = score_map
        self.feature_names_in_ = X.columns
        self.n_correlated_features_ = len(correlated_features)

        if self.verbose:
            print(
                f"Number of highly correlated features: {self.n_correlated_features_}"
            )

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "features_to_keep_")
        X = self._validate_df(X)

        if self.verbose:
            print(f"Dropped {len(self.features_to_drop_)} highly correlated features.")

        return X[self.features_to_keep_]

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> Sequence[str]:
        check_is_fitted(self, "features_to_keep_")
        return self.features_to_keep_

    @staticmethod
    def _break_ties(corr_group: list[str], score_map: dict[str, int]) -> list[str]:
        """Keep the feature with the lowest score; return the rest as drop candidates."""
        # TODO: Design more robust rules (reproductibility, explainability, simplicity)
        feature_scores = [score_map[f] for f in corr_group]
        min_index = feature_scores.index(min(feature_scores))
        corr_group = list(corr_group)
        corr_group.pop(min_index)
        return corr_group

    @staticmethod
    def _validate_df(X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "HighCorrelationFilter requires a pandas DataFrame as input."
            )
        return X


class ExtremeAwareBinner(TransformerMixin, BaseEstimator):
    """
    Generates low, medium, high bins, with separate bins for
    extreme high and low values if they exist.
    based on IQR-derived thresholds, computed per-column at fit time.

    Args:
    k: A user-defined constant that determines what is considered an "extreme" value.
        Higher values push extremes out further from the median. Default=1.5
    """

    def __init__(self, k: float = 1.5):
        self.k = k

    def fit(self, X: pd.DataFrame, y: ArrayLike | None = None) -> Self:
        X = self._validate_df(X)
        # Select numerical columns
        numerical_columns = X.select_dtypes(include=np.number).columns.to_list()

        bin_ranges = {}
        bin_edges = {}
        bin_labels = {}

        for col in numerical_columns:
            x = X[col].dropna()
            q1 = x.quantile(0.25)
            q3 = x.quantile(0.75)
            iqr = q3 - q1

            # Calculate what would be considered the lower and upper extreme thresholds
            lower_extreme = q1 - self.k * iqr
            upper_extreme = q3 + self.k * iqr

            # Select the normal (non-extreme) values
            normal = x[(x >= lower_extreme) & (x <= upper_extreme)]

            # Define the low and high thresholds within the normal range
            low = normal.quantile(1 / 3)
            high = normal.quantile(2 / 3)

            edges = [-np.inf, lower_extreme, low, high, upper_extreme, np.inf]
            labels = ["extreme_low", "low", "medium", "high", "extreme_high"]

            # Merge bins together if they have the same value
            dedup_edges = [edges[0]]
            dedup_labels: list[str] = []
            for edge, label in zip(edges[1:], labels):
                if edge == dedup_edges[-1]:
                    continue
                dedup_edges.append(edge)
                dedup_labels.append(label)

            bin_ranges[col] = {
                label: (dedup_edges[i], dedup_edges[i + 1])
                for i, label in enumerate(dedup_labels)
            }
            bin_edges[col] = dedup_edges
            bin_labels[col] = dedup_labels

        self.bin_ranges_ = bin_ranges
        self.bin_edges_ = bin_edges
        self.bin_labels_ = bin_labels
        self.fit_numerical_columns_ = numerical_columns
        self.feature_names_in_ = X.columns.to_list()

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "bin_edges_")
        X = self._validate_df(X).copy()

        # numerical_columns = X.select_dtypes(include=np.number).columns.to_list()

        for col in X.columns:
            if col not in self.fit_numerical_columns_:
                # Skip if column hasn't been fit
                continue
            # for col in numerical_columns:
            #     if col not in X.columns:
            #         # Skip if column absent
            #         continue

            X[col] = pd.cut(
                X[col],
                bins=self.bin_edges_[col],
                labels=self.bin_labels_[col],
            )
        return X

    def get_ranges(self) -> pd.DataFrame:
        check_is_fitted(self, "bin_ranges_")
        return pd.DataFrame(self.bin_ranges_).T

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> Sequence[str]:
        check_is_fitted(self, "feature_names_in_")
        # Binning doesn't rename/remove columns
        return self.feature_names_in_

    @staticmethod
    def _validate_df(X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ExtremeAwareBinner requires a pandas DataFrame as input.")
        return X

    def plot_ranges(self, X: pd.DataFrame, feature_name: str) -> None:
        """
        Plot the ranges on a histogram of the unbinned feature.

        Args:
            X: Dataframe of unbinned features.
            feature_name: Name of feature to plot.
        """
        check_is_fitted(self, "bin_ranges_")

        _, ax = plt.subplots(figsize=(8, 5))
        ax.hist(X[feature_name], bins="auto", color="steelblue", edgecolor="white")

        vlines = self.bin_edges_[feature_name][1:-1]
        short_labels = {
            "extreme_low": "ext_low",
            "low": "low",
            "medium": "high",
            "high": "ext_high",
        }
        vline_labels_dict = {
            v: short_labels[label]
            for v, label in zip(vlines, self.bin_labels_[feature_name])
        }

        data_min, data_max = X[feature_name].min(), X[feature_name].max()
        visible_vlines = [v for v in vlines if data_min <= v <= data_max]

        for v in visible_vlines:
            ax.axvline(
                x=v,
                color="red",
                linestyle="--",
                linewidth=1.5,
                label=f"{vline_labels_dict.get(v, str(v))}={v:.2e}",
            )

        ax.legend()
        ax.set_title(f"{feature_name}")
        plt.tight_layout()
        plt.show()


class DynamicBinningProcess(TransformerMixin, BaseEstimator):
    """
    Wraps optbinning's BinningProcess to discretize numerical columns only.
    categorical_variables are left completely untouched (passed through as-is);
    binned numerical columns are relabeled to generic ordinal levels
    ("level1", "level2", ...) rather than optbinning's raw bin edges/WoE, since
    Aleph mode declarations require categorical, not continuous, values and
    interval-style labels aren't valid Prolog atoms.

    variable_names are resolved from X.columns at fit time rather than fixed
    when the estimator is constructed. This lets it sit downstream of
    feature-selection steps in a Pipeline (e.g. RobustCOVThreshold,
    HighCorrelationFilter) whose surviving columns aren't known until those
    steps are fit.

    Args:
        categorical_variables: Column names to leave untouched (not binned).
            Names not present in X at fit time are ignored.
        **binning_kwargs: Forwarded to optbinning.BinningProcess (e.g. max_n_bins).
    """

    def __init__(
        self,
        categorical_variables: Sequence[str] | None = None,
        **binning_kwargs: Any,
    ) -> None:
        self.categorical_variables = categorical_variables
        self.binning_kwargs = binning_kwargs

    # Reimplement/override `BaseEstimator.get_params` and `set_params`, since it
    # doesn't detect `binning_kwargs`. This ensures params transfer properly when
    # `clone()` is used (in GridSearchCV for example).
    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {
            "categorical_variables": self.categorical_variables,
            **self.binning_kwargs,
        }

    def set_params(self, **params: Any) -> Self:
        if "categorical_variables" in params:
            self.categorical_variables = params.pop("categorical_variables")
        self.binning_kwargs.update(params)
        return self

    def fit(self, X: pd.DataFrame, y: ArrayLike | None = None) -> Self:
        X = self._validate_df(X)
        self.categorical_variables_ = [
            c for c in (self.categorical_variables or []) if c in X.columns
        ]
        self.numerical_variables_ = [
            c for c in X.columns if c not in set(self.categorical_variables_)
        ]
        self.feature_names_in_ = X.columns.to_list()

        le = LabelEncoder()
        # Convery y to ints
        y_ints = le.fit_transform(y)

        self.binning_process_ = BinningProcess(
            variable_names=self.numerical_variables_,
            **self.binning_kwargs,
        )
        self.binning_process_.fit(X[self.numerical_variables_], y_ints)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "binning_process_")
        X = self._validate_df(X)

        if not self.numerical_variables_:
            # Nothing to bin (every column was declared categorical);
            # optbinning would hand back an empty ndarray here.
            return X[self.feature_names_in_]

        indices = self.binning_process_.transform(
            X[self.numerical_variables_], metric="indices"
        )
        levels = indices.astype(int).add(1).astype(str).radd("level")

        result = pd.concat([levels, X[self.categorical_variables_]], axis=1)
        return result[self.feature_names_in_]

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> Sequence[str]:
        check_is_fitted(self, "feature_names_in_")
        return self.feature_names_in_

    def get_ranges(self) -> pd.DataFrame:
        """
        The interval each generic level label stands for, per binned feature.
        """
        check_is_fitted(self, "binning_process_")

        ranges = {}
        for col in self.numerical_variables_:
            optb = self.binning_process_.get_binned_variable(col)
            # build() appends Special/Missing/Totals rows after the real bins.
            bins = optb.binning_table.build()["Bin"].iloc[: len(optb.splits) + 1]
            ranges[col] = {f"level{i + 1}": b for i, b in enumerate(bins)}

        n_levels = max((len(r) for r in ranges.values()), default=0)
        columns = [f"level{i + 1}" for i in range(n_levels)]
        return pd.DataFrame(ranges).T.reindex(columns=columns)

    def __getattr__(self, name: str) -> Any:
        # Forwards summary(), get_binned_variable(), etc. to the fitted
        # BinningProcess.
        try:
            binning_process = self.__dict__["binning_process_"]
        except KeyError as e:
            raise AttributeError(name) from e
        return getattr(binning_process, name)

    @staticmethod
    def _validate_df(X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "DynamicBinningProcess requires a pandas DataFrame as input."
            )
        return X


class MultiHotEncoder(TransformerMixin, BaseEstimator):
    """
    Breaks down columns with values that can contain multiple classes in one string.
    Default behaviour is to separate strings by "-".
    One-hot encodes the rest as normal.
    """

    def __init__(self, columns: list[str] | None = None, sep: str = "-") -> None:
        self.columns = columns
        self.sep = sep

    def fit(self, X: pd.DataFrame, y: None = None) -> Self:
        columns = self.columns or X.select_dtypes(exclude="number").columns.tolist()
        self.columns_ = columns
        self.tokens_ = {
            col: sorted(set(X[col].dropna().astype(object).str.split(self.sep).sum()))
            for col in columns
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "tokens_")
        new_cols = {}
        for col, tokens in self.tokens_.items():
            split = X[col].astype(object).str.split(self.sep)
            for tok in tokens:
                new_cols[f"{col}_{tok}"] = split.apply(
                    lambda vals, tok=tok: tok in vals
                    if isinstance(vals, list)
                    else False
                ).astype(int)
        return pd.concat(
            [X.drop(columns=self.columns_), pd.DataFrame(new_cols, index=X.index)],
            axis=1,
        )
