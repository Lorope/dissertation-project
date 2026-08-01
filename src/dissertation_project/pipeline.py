from collections.abc import Sequence
from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from dissertation_project.aleph_util import AlephClassifier
from dissertation_project.models import (
    CatBoostDataFrameClassifier,
    RuleFitDataFrameClassifier,
)
from dissertation_project.transforms import (
    DynamicBinningProcess,
    ExtremeAwareBinner,
    HighCorrelationFilter,
    MultiHotEncoder,
    RobustCOVThreshold,
)


def make_aleph_pipeline(
    *,
    radiomics_cols: Sequence[str] | None = None,
    bin_type: str = "eab",
    # score_map: dict[str, int] | None = None,
    verbose: bool = False,
    thresh_filter_params: dict[str, Any] | None = None,
    corr_filter_params: dict[str, Any] | None = None,
    optbin_params: dict[str, Any] | None = None,
    eab_params: dict[str, Any] | None = None,
    aleph_params: dict[str, Any] | None = None,
) -> Pipeline:
    # Set defaults
    thresh_filter_params = thresh_filter_params or {"threshold": 0.1}
    corr_filter_params = corr_filter_params or {"threshold": 0.9}
    optbin_params = optbin_params or {"max_n_bins": 5}
    eab_params = eab_params or {"k": 2}
    aleph_params = aleph_params or {}

    thresh_filter = RobustCOVThreshold(verbose=verbose, **thresh_filter_params)

    corr_filter = HighCorrelationFilter(
        columns=list(radiomics_cols) if radiomics_cols else None,
        # score_map=score_map,
        verbose=verbose,
        **corr_filter_params,
    )

    if bin_type == "optbin":
        binner = DynamicBinningProcess(**optbin_params)
    elif bin_type == "eab":
        binner = ExtremeAwareBinner(**eab_params)
    else:
        raise ValueError(f"Got invalid bin type: {bin_type!r}")

    classifier = AlephClassifier(
        radiomics_cols=radiomics_cols, verbose=verbose, **aleph_params
    )

    return Pipeline(
        [
            ("threshold", thresh_filter),
            ("corr_filter", corr_filter),
            ("binner", binner),
            ("aleph", classifier),
        ]
    )


def make_catboost_pipeline(
    *,
    radiomics_cols: Sequence[str] | None = None,
    cov_threshold: float = 0.1,
    corr_threshold: float = 0.90,
    score_map: dict[str, int] | None = None,
    k: float = 2.0,
    verbose_transforms: bool = False,
    **model_params: Any,
) -> Pipeline:
    if score_map is None and radiomics_cols is not None:
        score_map = {col: i for i, col in enumerate(radiomics_cols)}

    classifier = CatBoostDataFrameClassifier(**model_params)

    return Pipeline(
        [
            (
                "threshold",
                RobustCOVThreshold(cov_threshold, verbose=verbose_transforms),
            ),
            (
                "corr_filter",
                HighCorrelationFilter(
                    corr_threshold,
                    columns=list(radiomics_cols) if radiomics_cols else None,
                    score_map=score_map,
                    verbose=verbose_transforms,
                ),
            ),
            ("binner", ExtremeAwareBinner(k=k)),
            ("clf", classifier),
        ]
    )


def make_rulefit_pipeline(
    *,
    radiomics_cols: Sequence[str] | None = None,
    cov_threshold: float = 0.1,
    corr_threshold: float = 0.90,
    score_map: dict[str, int] | None = None,
    k: float = 2.0,
    verbose_transforms: bool = False,
    **model_params: Any,
) -> Pipeline:
    if score_map is None and radiomics_cols is not None:
        score_map = {col: i for i, col in enumerate(radiomics_cols)}

    classifier = RuleFitDataFrameClassifier(**model_params)

    return Pipeline(
        [
            (
                "threshold",
                RobustCOVThreshold(cov_threshold, verbose=verbose_transforms),
            ),
            (
                "corr_filter",
                HighCorrelationFilter(
                    corr_threshold,
                    columns=list(radiomics_cols) if radiomics_cols else None,
                    score_map=score_map,
                    verbose=verbose_transforms,
                ),
            ),
            ("binner", ExtremeAwareBinner(k=k)),
            ("onehot", MultiHotEncoder()),
            ("clf", classifier),
        ]
    )


def make_classic_ml_pipeline(
    model: str,
    *,
    radiomics_cols: Sequence[str] | None = None,
    cov_threshold: float = 0.1,
    corr_threshold: float = 0.90,
    score_map: dict[str, int] | None = None,
    k: float = 2.0,
    verbose_transforms: bool = False,
    **model_params: Any,
) -> Pipeline:
    if score_map is None and radiomics_cols is not None:
        score_map = {col: i for i, col in enumerate(radiomics_cols)}

    match model:
        case "decision_tree":
            classifier = DecisionTreeClassifier(**model_params)
        case "random_forest":
            classifier = RandomForestClassifier(**model_params)
        case "svc":
            classifier = SVC(**model_params)
        case _:
            raise ValueError(f"Invalid model choice: {model!r}.")

    return Pipeline(
        [
            (
                "threshold",
                RobustCOVThreshold(cov_threshold, verbose=verbose_transforms),
            ),
            (
                "corr_filter",
                HighCorrelationFilter(
                    corr_threshold,
                    columns=list(radiomics_cols) if radiomics_cols else None,
                    score_map=score_map,
                    verbose=verbose_transforms,
                ),
            ),
            ("binner", ExtremeAwareBinner(k=k)),
            ("onehot", MultiHotEncoder()),
            ("clf", classifier),
        ]
    )
