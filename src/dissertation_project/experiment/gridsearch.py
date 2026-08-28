import warnings
from argparse import ArgumentParser
from collections.abc import Mapping, Sequence
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
)

from dissertation_project.experiment.constants import (
    RADIOMICS_ONLY_GRID_KEYS,
    SAVED_MODELS_PATH,
    BinningDefaultParams,
    ModelDefaultParams,
    ModelParamGrid,
)
from dissertation_project.experiment.data import load_preprocessed_data
from dissertation_project.pipeline import make_pipeline

warnings.filterwarnings(
    "ignore",
    message=".*force_all_finite.*",
    category=FutureWarning,
)


def run_gridsearch_fit(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_idx: np.ndarray,
    groups: pd.Series,
    radiomics_cols: list[str],
    clinical_cols: list[str],
    model: str,
    use_radiomics: bool,
    use_clinical: bool,
    model_params: Mapping[str, Any],
    optbin_params: Mapping[str, Any],
    parameter_grid: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    n_jobs: int = -1,
) -> None:
    pipe = make_pipeline(
        model=model,
        use_radiomics=use_radiomics,
        use_clinical=use_clinical,
        bin_type="optbin",
        radiomics_cols=radiomics_cols,
        clinical_cols=clinical_cols,
        verbose=False,
        model_params=model_params,
        optbin_params=optbin_params,
    )

    # A grid is either one mapping or several
    grids = (
        [parameter_grid]
        if isinstance(parameter_grid, Mapping)
        else list(parameter_grid)
    )
    if not use_radiomics:
        grids = [
            {k: v for k, v in g.items() if k not in RADIOMICS_ONLY_GRID_KEYS}
            for g in grids
        ]

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    scoring = ["precision_macro", "recall_macro", "accuracy", "balanced_accuracy"]

    gs = GridSearchCV(
        estimator=pipe,
        param_grid=grids,
        scoring=scoring,
        cv=cv,
        n_jobs=n_jobs,
        refit="balanced_accuracy",  # Refit the model on the whole dataset with best params according to this scoring (accuracy)
        verbose=2,
        error_score="raise",
    )

    # Do threading parallel backend for compatibility with `spawn` for Aleph and PyGol
    with parallel_config(backend="threading"):
        gs.fit(X_train, y_train, groups=groups.iloc[train_idx])

    model_save_name = f"fitted_{model}"
    if use_clinical:
        model_save_name += "_cli"
    if use_radiomics:
        model_save_name += "_rad"
    model_save_name += ".joblib"

    joblib.dump(gs, SAVED_MODELS_PATH / model_save_name)


def main() -> None:
    parser = ArgumentParser()

    parser.add_argument("model", type=str, help="Model type")
    parser.add_argument(
        "--no_rad",
        action="store_true",
        default=False,
        help="Don't use radiomics features.",
    )
    parser.add_argument(
        "--no_cli",
        action="store_true",
        default=False,
        help="Don't use clinical features.",
    )
    parser.add_argument(
        "--n_jobs",
        action="store",
        default=-1,
        type=int,
    )

    args = parser.parse_args()

    data_dict = load_preprocessed_data()

    parameter_grid: Mapping[str, Any] | Sequence[Mapping[str, Any]]

    if args.model == "aleph":
        model_params = ModelDefaultParams.ALEPH
        parameter_grid = dict(ModelParamGrid.ALEPH)
    elif args.model == "catboost":
        model_params = ModelDefaultParams.CATBOOST
        parameter_grid = dict(ModelParamGrid.CATBOOST)
    elif args.model == "random_forest":
        model_params = ModelDefaultParams.RANDOMFOREST
        parameter_grid = dict(ModelParamGrid.RANDOMFOREST)
    elif args.model == "svc":
        model_params = ModelDefaultParams.SVC
        parameter_grid = [dict(g) for g in ModelParamGrid.SVC]
    elif args.model == "pygol":
        model_params = ModelDefaultParams.PYGOL
        parameter_grid = [dict(g) for g in ModelParamGrid.PYGOL]
    elif args.model == "rulefit":
        model_params = ModelDefaultParams.RULEFIT
        parameter_grid = dict(ModelParamGrid.RULEFIT)
    else:
        raise ValueError(f"Got invalid model type: {args.model}")

    SAVED_MODELS_PATH.mkdir(parents=True, exist_ok=True)

    run_gridsearch_fit(
        X_train=cast(pd.DataFrame, data_dict["X_train"]),
        y_train=cast(pd.Series, data_dict["y_train"]),
        train_idx=cast(np.ndarray, data_dict["train_idx"]),
        groups=cast(pd.Series, data_dict["groups"]),
        radiomics_cols=cast(list[str], data_dict["radiomics_cols"]),
        clinical_cols=cast(list[str], data_dict["clinical_cols"]),
        model=args.model,
        use_radiomics=not args.no_rad,
        use_clinical=not args.no_cli,
        model_params=model_params,
        optbin_params=BinningDefaultParams.OPTBIN,
        parameter_grid=parameter_grid,
        n_jobs=args.n_jobs,
    )


if __name__ == "__main__":
    main()
