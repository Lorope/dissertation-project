import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
import matplotlib.pyplot as plt
from typing import Self, Sequence
from numpy.typing import ArrayLike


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
