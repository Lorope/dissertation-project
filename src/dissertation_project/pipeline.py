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
    cov_threshold: float = 0.1,
    corr_threshold: float = 0.90,
    score_map: dict[str, int] | None = None,
    k: float = 2.0,
    verbose: bool = False,
    **aleph_params: Any,
) -> Pipeline:
    """
    Build the full radiomics -> Aleph pipeline: variance filtering,
    correlation filtering, IQR binning, then ILP rule induction.

    Args:
        radiomics_cols: Radiomics columns, used both for the correlation
            filter's scope and for the Aleph mode declarations. Auto-detected
            from the dataframe at fit time if None.
        cov_threshold: RobustCOVThreshold threshold.
        corr_threshold: HighCorrelationFilter Spearman threshold.
        score_map: HighCorrelationFilter tie-break scores. Defaults to
            radiomics_cols order when those are given.
        k: ExtremeAwareBinner extremeness constant.
        verbose: Passed to every step.
        classifier: A prebuilt AlephClassifier. Overrides aleph_params.
        **aleph_params: AlephClassifier settings, e.g. clauselength, noise,
            minacc, search, evalfn, use_clinical.
    """
    if score_map is None and radiomics_cols is not None:
        score_map = {col: i for i, col in enumerate(radiomics_cols)}

    binner = ExtremeAwareBinner(k=k)

    classifier = AlephClassifier(
        radiomics_cols=radiomics_cols, verbose=verbose, **aleph_params
    )

    return Pipeline(
        [
            ("threshold", RobustCOVThreshold(cov_threshold, verbose=verbose)),
            (
                "corr_filter",
                HighCorrelationFilter(
                    corr_threshold,
                    columns=list(radiomics_cols) if radiomics_cols else None,
                    score_map=score_map,
                    verbose=verbose,
                ),
            ),
            ("binner", binner),
            ("aleph", classifier),
        ]
    )


def make_aleph_pipeline_optbin(
    radiomics_cols: Sequence[str] | None = None,
    *,
    cov_threshold: float = 0.1,
    corr_threshold: float = 0.90,
    score_map: dict[str, int] | None = None,
    categorical_variables: list[str],
    verbose: bool = False,
    **aleph_params: Any,
) -> Pipeline:
    if score_map is None and radiomics_cols is not None:
        score_map = {col: i for i, col in enumerate(radiomics_cols)}

    classifier = AlephClassifier(
        radiomics_cols=radiomics_cols, verbose=verbose, **aleph_params
    )

    binner = DynamicBinningProcess(
        categorical_variables=categorical_variables,
        max_n_bins=5,
    )

    return Pipeline(
        [
            ("threshold", RobustCOVThreshold(cov_threshold, verbose=verbose)),
            (
                "corr_filter",
                HighCorrelationFilter(
                    corr_threshold,
                    columns=list(radiomics_cols) if radiomics_cols else None,
                    score_map=score_map,
                    verbose=verbose,
                ),
            ),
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
