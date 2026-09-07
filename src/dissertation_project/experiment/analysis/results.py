"""
Cross-model results tables, the clinical/radiomics feature set reduction
(ablation) and the model-vs-model comparison.

For every fitted GridSearchCV in `artifacts/models/` it reports:

- holdout metrics
- cross-validated scores of the selected hyperparameters
- how much the clinical and radiomics feature blocks each contribute
    (holdout delta with a patient-clustered bootstrap CI and McNemar's test)
- every pair of models against each other on one feature set, with the same
    paired statistics.
"""

from typing import Any, cast

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from tqdm import tqdm

from dissertation_project.experiment.constants import (
    SAVED_MODELS_PATH,
    SAVED_RESULTS_PATH,
)
from dissertation_project.experiment.data import load_preprocessed_data
from dissertation_project.pipeline import MODELS

POSITIVE_LABEL = "MALIGNANT"
NEGATIVE_LABEL = "BENIGN"

# Feature set label -> suffix of the artifact filename gridsearch.py saves.
FEATURE_SETS = {"cli+rad": "_cli_rad", "cli": "_cli", "rad": "_rad"}

# Metric on which the contribution and model comparison tables are computed
METRIC = "balanced_accuracy"

# Feature set the pairwise model comparison is run on.
COMPARISON_FEATURE_SET = "cli+rad"

# Number of bootstrap samples
N_BOOT = 2000
# Random seed for bootstrap sampling
SEED = 0


def metric_score(y_true: NDArray[Any], y_pred: NDArray[Any]) -> float:
    # NOTE: Change this if changing the METRIC constant
    return float(balanced_accuracy_score(y_true, y_pred))


def compute_metrics(y_true: NDArray[Any], y_pred: NDArray[Any]) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "sensitivity": float(
            recall_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "specificity": float(
            recall_score(y_true, y_pred, pos_label=NEGATIVE_LABEL, zero_division=0)
        ),
    }


def bootstrap_resamples(
    patients: NDArray[Any], rng: np.random.Generator
) -> list[NDArray[np.int64]]:
    """
    Draw `N_BOOT` sets of holdout row indices for the bootstrap.

    Importantly, it resamples patients rather than rows, to keep lesions
    from the same patient together.

    The same sets are reused for every comparison, so the intervals are all
    drawn against a common set of resamples.
    """
    unique_patients = np.unique(patients)
    rows_of = {p: np.flatnonzero(patients == p) for p in unique_patients}
    return [
        np.concatenate(
            [rows_of[p] for p in rng.choice(unique_patients, size=len(unique_patients))]
        )
        for _ in tqdm(range(N_BOOT), total=N_BOOT, desc="Drawing bootstrap samples:")
    ]


def bootstrap_ci(
    y_true: NDArray[Any],
    pred_a: NDArray[Any],
    pred_b: NDArray[Any],
    resamples: list[NDArray[np.int64]],
) -> tuple[float, float]:
    """
    95% percentile CI for metric(a) - metric(b) on the holdout, over the
    patient-clustered resamples from `bootstrap_resamples`.
    """
    deltas = [
        metric_score(y_true[idx], pred_a[idx]) - metric_score(y_true[idx], pred_b[idx])
        for idx in resamples
    ]
    low, high = np.percentile(deltas, [2.5, 97.5])
    return float(low), float(high)


def mcnemar(
    y_true: NDArray[Any], pred_a: NDArray[Any], pred_b: NDArray[Any]
) -> tuple[int, int, float]:
    """
    Exact McNemar test on two prediction vectors. Calculates the probability
    of the observed data if we assume that the two perform equally.

    Returns:
        (
            num rows only a gets right,
            num rows only b gets right,
            two-sided p-value on those discordant pairs,
        )
    """
    a_correct = pred_a == y_true
    b_correct = pred_b == y_true
    num_only_a_correct = int(np.sum(a_correct & ~b_correct))
    num_only_b_correct = int(np.sum(~a_correct & b_correct))
    num_discordant_rows = num_only_a_correct + num_only_b_correct
    if num_discordant_rows:
        p = float(binomtest(k=num_only_a_correct, n=num_discordant_rows, p=0.5).pvalue)
    else:
        # If there are no disagreements, there is no proof that they're different at all
        p = 1.0
    return num_only_a_correct, num_only_b_correct, p


def pairwise_comparisons(
    y_true: NDArray[Any],
    predictions: dict[tuple[str, str], NDArray[Any]],
    resamples: list[NDArray[np.int64]],
    feature_set: str,
) -> pd.DataFrame:
    """
    Every unordered pair of models against each other on one feature set.
    """
    available = [model for model in MODELS if (model, feature_set) in predictions]
    rows = []
    for position, model_a in enumerate(available):
        for model_b in available[position + 1 :]:
            pred_a = predictions[(model_a, feature_set)]
            pred_b = predictions[(model_b, feature_set)]
            score_a = metric_score(y_true, pred_a)
            score_b = metric_score(y_true, pred_b)
            ci_low, ci_high = bootstrap_ci(y_true, pred_a, pred_b, resamples)
            num_only_a_correct, num_only_b_correct, p_value = mcnemar(
                y_true, pred_a, pred_b
            )
            rows.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "features": feature_set,
                    f"{METRIC}_a": score_a,
                    f"{METRIC}_b": score_b,
                    "delta": score_a - score_b,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "only_a_correct": num_only_a_correct,
                    "only_b_correct": num_only_b_correct,
                    "mcnemar_p": p_value,
                }
            )

    comparisons = pd.DataFrame(rows)
    # A single fitted model on this feature set leaves nothing to compare.
    if comparisons.empty:
        return comparisons
    return comparisons.set_index(["model_a", "model_b"])


def write_table(table: pd.DataFrame, stem: str) -> None:
    rounded = table.round(4)
    rounded.to_csv(SAVED_RESULTS_PATH / f"{stem}.csv")
    rounded.to_latex(
        SAVED_RESULTS_PATH / f"{stem}.tex", float_format="%.3f", escape=True
    )


def show(title: str, table: pd.DataFrame) -> None:
    print(f"\n== {title} ==")
    print(table.round(4).to_string())


def main() -> None:
    # Load-in data
    data = load_preprocessed_data()
    X_test = cast(pd.DataFrame, data["X_test"])
    y_true = cast(pd.Series, data["y_test"]).to_numpy()
    test_idx = cast(NDArray[np.int64], data["test_idx"])
    patients = cast(pd.Series, data["groups"]).iloc[test_idx].to_numpy()

    SAVED_RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    cache_path = SAVED_RESULTS_PATH / "predictions.csv"

    # Load cached predictions because PyGol and Aleph take time to predict
    cache = pd.DataFrame(index=X_test.index)
    if cache_path.is_file():
        loaded = pd.read_csv(cache_path, index_col=0)
        # Only load cache if the index matches test set index
        if loaded.index.equals(X_test.index):
            cache = loaded

    # Init predictions mapping (model, feature-set) to predictions
    predictions: dict[tuple[str, str], NDArray[Any]] = {}
    # Init list of rows for holdout set metrics
    holdout_rows = []
    cv_means: dict[tuple[str, str], float] = {}
    # Init the list of rows containing mean and std CV results for the
    # best hyperparams
    cv_rows = []
    # Init the list of best params for each model + feature-set
    param_rows = []

    for model in MODELS:
        for feature_set, suffix in FEATURE_SETS.items():
            # Generate prediction cache if it doesn't exist yet
            path = SAVED_MODELS_PATH / f"fitted_{model}{suffix}.joblib"
            if not path.is_file():
                continue
            gs_model: GridSearchCV = joblib.load(path)
            pipe: Pipeline = gs_model.best_estimator_
            key = f"{model}|{feature_set}"
            if key not in cache.columns:
                print(f"predicting {key} ...")
                cache[key] = np.asarray(pipe.predict(X_test), dtype=object)
                # Saved per cell so a crash keeps the slow predictions.
                cache.to_csv(cache_path)

            # Update the predictions dict for the current model + feature-set combo
            y_pred = cache[key].to_numpy()
            predictions[(model, feature_set)] = y_pred

            # Update holdout set metrics
            holdout_rows.append(
                {
                    "model": model,
                    "features": feature_set,
                    **compute_metrics(y_true, y_pred),
                }
            )

            # Collect the best CV results
            cv_results = gs_model.cv_results_
            best_index = gs_model.best_index_
            cv_row: dict[str, Any] = {"model": model, "features": feature_set}
            # Loop over the metrics gridsearch.py passed to GridSearchCV
            for metric in (
                "balanced_accuracy",
                "accuracy",
                "precision_macro",
                "recall_macro",
            ):
                cv_row[f"{metric}_mean"] = cv_results[f"mean_test_{metric}"][best_index]
                cv_row[f"{metric}_std"] = cv_results[f"std_test_{metric}"][best_index]
            cv_row["n_candidates"] = len(cv_results["params"])
            cv_rows.append(cv_row)

            cv_means[(model, feature_set)] = float(cv_row[f"{METRIC}_mean"])

            # Collect the best params for the (model, feature-set) combo
            param_rows.append(
                {
                    "model": model,
                    "features": feature_set,
                    **{
                        param: value.tolist()
                        if isinstance(value, np.ndarray)
                        else value
                        for param, value in gs_model.best_params_.items()
                    },
                }
            )

    if not holdout_rows:
        raise FileNotFoundError(
            f"No fitted_*.joblib artifacts found in {SAVED_MODELS_PATH}. "
            "Run the grid searches first."
        )

    # Create feature-set contributions table

    # The contribution of a feature-set is score(cli+rad) - score(remaining),
    # Where "remaining" is the features that remain after removing the
    # feature-set of interest.

    rng = np.random.default_rng(SEED)
    # Drawn once and shared by the contribution and comparison tables.
    resamples = bootstrap_resamples(patients, rng)

    contribution_rows = []
    for model in MODELS:
        # Move on if there is no baseline (all features)
        if (model, "cli+rad") not in predictions:
            continue
        pred_full = predictions[(model, "cli+rad")]

        for removed_feats, remaining_feats in (
            ("clinical", "rad"),
            ("radiomics", "cli"),
        ):
            if (model, remaining_feats) not in predictions:
                continue
            # Get the predictions using only the remaining feature set
            pred_remaining = predictions[(model, remaining_feats)]
            delta = metric_score(y_true, pred_full) - metric_score(
                y_true, pred_remaining
            )
            # Get confidence intervals for the score difference by bootstrapping
            ci_low, ci_high = bootstrap_ci(y_true, pred_full, pred_remaining, resamples)
            num_only_full_correct, num_only_remaining_correct, p_value = mcnemar(
                y_true, pred_full, pred_remaining
            )
            contribution_rows.append(
                {
                    "model": model,
                    "contribution": removed_feats,
                    "remaining": remaining_feats,
                    "delta": delta,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "only_full_correct": num_only_full_correct,
                    "only_remaining_correct": num_only_remaining_correct,
                    "mcnemar_p": p_value,
                    # Get the difference in performance over the CV folds too
                    "cv_delta": cv_means[(model, "cli+rad")]
                    - cv_means[(model, remaining_feats)],
                }
            )

    # Create the model vs model comparison table
    comparisons = pairwise_comparisons(
        y_true, predictions, resamples, COMPARISON_FEATURE_SET
    )

    holdout = pd.DataFrame(holdout_rows).set_index(["model", "features"])
    cv_scores = pd.DataFrame(cv_rows).set_index(["model", "features"])
    contributions = pd.DataFrame(contribution_rows).set_index(["model", "contribution"])

    show("Holdout (view level)", holdout)
    show("Cross-validation at the selected hyperparameters", cv_scores)
    show(f"Feature-block contributions ({METRIC})", contributions)
    if not comparisons.empty:
        show(f"Model vs model on {COMPARISON_FEATURE_SET} ({METRIC})", comparisons)

    write_table(holdout, "results_holdout")
    write_table(cv_scores, "results_cv")
    write_table(contributions, "contributions")
    if not comparisons.empty:
        write_table(comparisons, "model_comparison")
    pd.DataFrame(param_rows).set_index(["model", "features"]).to_csv(
        SAVED_RESULTS_PATH / "best_params.csv"
    )
    print(f"\nTables written to {SAVED_RESULTS_PATH}.")


if __name__ == "__main__":
    main()
