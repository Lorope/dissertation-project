from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from dissertation_project.aleph_util import AlephClassifier, AlephConstructorCBISDDSM
from dissertation_project.models import (
    CatBoostDataFrameClassifier,
    RuleFitDataFrameClassifier,
)
from dissertation_project.pygol_util import PyGolClassifier
from dissertation_project.transforms import (
    DynamicBinningProcess,
    ExtremeAwareBinner,
    FeatureSetSelector,
    HighCorrelationFilter,
    MultiHotEncoder,
    RobustCOVThreshold,
)


@dataclass(frozen=True)
class _ModelSpec:
    """What a model needs from the feature-engineering steps in front of it.

    build: called with the model's own params only.
    needs_onehot: input must be numeric, so binned/categorical columns are
        expanded by MultiHotEncoder first.
    needs_binning: cannot consume continuous features at all (Aleph mode
        declarations take constants, not numbers).
    needs_scaling: min-max feature scaling for estimators that need it.
    """

    build: Callable[..., BaseEstimator]
    needs_onehot: bool
    needs_binning: bool = False
    needs_scaling: bool = False


_MODEL_REGISTRY: dict[str, _ModelSpec] = {
    "aleph": _ModelSpec(AlephClassifier, needs_onehot=False, needs_binning=True),
    "pygol": _ModelSpec(PyGolClassifier, needs_onehot=False, needs_binning=True),
    # CatBoost takes the binned string columns directly as cat_features.
    "catboost": _ModelSpec(CatBoostDataFrameClassifier, needs_onehot=False),
    "rulefit": _ModelSpec(RuleFitDataFrameClassifier, needs_onehot=True),
    "random_forest": _ModelSpec(RandomForestClassifier, needs_onehot=True),
    "decision_tree": _ModelSpec(DecisionTreeClassifier, needs_onehot=True),
    "svc": _ModelSpec(SVC, needs_onehot=True, needs_scaling=True),
}

BIN_TYPES = ("eab", "optbin", "none")

MODELS = tuple(_MODEL_REGISTRY)


def make_pipeline(
    model: str,
    *,
    use_radiomics: bool = True,
    use_clinical: bool = True,
    bin_type: str = "eab",
    radiomics_cols: Sequence[str] | None = None,
    clinical_cols: Sequence[str] | None = None,
    onehot: bool | None = None,
    verbose: bool = False,
    thresh_filter_params: Mapping[str, Any] | None = None,
    corr_filter_params: Mapping[str, Any] | None = None,
    eab_params: Mapping[str, Any] | None = None,
    optbin_params: Mapping[str, Any] | None = None,
    model_params: Mapping[str, Any] | None = None,
) -> Pipeline:
    """
    Build a classification pipeline for one (model, binner, feature set) cell
    of the experiment grid.

    Steps, in order, named so that GridSearchCV params read the same whichever
    combination is chosen ("binner__k", "clf__noise", ...):

        select      always
        threshold   radiomics only  (RobustCOVThreshold)
        corr_filter radiomics only  (HighCorrelationFilter)
        binner      unless bin_type="none"
        onehot      models needing numeric input (MultiHotEncoder)
        clf         the classifier

    The two filters are radiomics-specific, so they are omitted entirely when
    use_radiomics=False rather than being turned loose on the handful of
    clinical columns.

    Args:
        model: One of MODELS.
        use_radiomics: Whether to feed the model the radiomics features.
        use_clinical: Whether to feed it the clinical/breast features. For
            Aleph this also sets its use_clinical flag, which controls whether
            those features get mode declarations at all.
        bin_type: "eab" (ExtremeAwareBinner), "optbin" (DynamicBinningProcess)
            or "none" to leave features continuous.
        radiomics_cols: Radiomics column names. If None they are inferred from
            the column names ("original" prefix) at fit time.
        clinical_cols: Clinical column names. Defaults to the clinical features
            Aleph knows how to declare; names absent from X are ignored.
        onehot: Overrides whether MultiHotEncoder is inserted. Defaults to what
            the model needs.
        verbose: Passed to the transformers and, if used, to AlephClassifier.
        thresh_filter_params: RobustCOVThreshold kwargs. Default threshold 0.1.
        corr_filter_params: HighCorrelationFilter kwargs (including score_map).
            Default threshold 0.9.
        eab_params: ExtremeAwareBinner kwargs. Default k=2.
        optbin_params: DynamicBinningProcess kwargs, forwarded to optbinning's
            BinningProcess. Default max_n_bins=5, and categorical_variables
            defaults to the clinical columns so they are passed through
            unbinned instead of being discretized into level labels.
        model_params: kwargs for the model itself.
    Returns:
        An unfitted sklearn Pipeline.
    """
    if model not in _MODEL_REGISTRY:
        raise ValueError(
            f"Invalid model choice: {model!r}. Valid choices: {list(MODELS)}."
        )
    if bin_type not in BIN_TYPES:
        raise ValueError(
            f"Got invalid bin type: {bin_type!r}. Valid choices: {list(BIN_TYPES)}."
        )
    if not (use_radiomics or use_clinical):
        raise ValueError("use_radiomics and use_clinical are both False.")

    spec = _MODEL_REGISTRY[model]
    if spec.needs_binning and bin_type == "none" and use_radiomics:
        raise ValueError(
            f"model={model!r} cannot consume continuous features; "
            f'bin_type="none" is only valid with use_radiomics=False.'
        )

    # Copied: these end up on the estimators, and defaults are filled in below.
    thresh_filter_params = dict(thresh_filter_params or {"threshold": 0.1})
    corr_filter_params = dict(corr_filter_params or {"threshold": 0.9})
    eab_params = dict(eab_params or {"k": 2})
    optbin_params = dict(optbin_params or {"max_n_bins": 5})
    model_params = dict(model_params or {})

    if clinical_cols is None:
        clinical_cols = AlephConstructorCBISDDSM.DEFAULT_CLINICAL_FEATURES

    steps: list[tuple[str, BaseEstimator]] = [
        (
            "select",
            FeatureSetSelector(
                use_radiomics=use_radiomics,
                use_clinical=use_clinical,
                radiomics_cols=radiomics_cols,
                clinical_cols=clinical_cols,
            ),
        )
    ]

    if use_radiomics:
        steps.append(
            ("threshold", RobustCOVThreshold(verbose=verbose, **thresh_filter_params))
        )
        steps.append(
            (
                "corr_filter",
                HighCorrelationFilter(
                    columns=list(radiomics_cols) if radiomics_cols else None,
                    verbose=verbose,
                    **corr_filter_params,
                ),
            )
        )

    if bin_type == "eab":
        steps.append(("binner", ExtremeAwareBinner(**eab_params)))
    elif bin_type == "optbin":
        optbin_params.setdefault("categorical_variables", list(clinical_cols))
        steps.append(("binner", DynamicBinningProcess(**optbin_params)))

    if spec.needs_onehot if onehot is None else onehot:
        steps.append(("onehot", MultiHotEncoder()))

    if spec.needs_scaling:
        steps.append(("scaler", MinMaxScaler().set_output(transform="pandas")))

    if model == "aleph":
        for reserved in ("radiomics_cols", "use_clinical"):
            if reserved in model_params:
                raise ValueError(
                    f"{reserved!r} is set from make_pipeline's own argument; "
                    f"remove it from model_params."
                )
        model_params.update(
            radiomics_cols=radiomics_cols, use_clinical=use_clinical, verbose=verbose
        )

    steps.append(("clf", spec.build(**model_params)))

    return Pipeline(steps)
