"""
Plot holdout ROC curves for the cli+rad models.

Models with a continuous score get a full curve. Aleph and PyGol output hard
labels only, so each is drawn as its single (FPR, TPR) operating point.
"""

from pathlib import Path
from typing import cast

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from dissertation_project.experiment.analysis.results import (
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
)
from dissertation_project.experiment.analysis.rules_analysis import (
    FONT_SIZE,
    IEEE_STYLE,
)
from dissertation_project.experiment.constants import (
    SAVED_MODELS_PATH,
    SAVED_RESULTS_PATH,
)
from dissertation_project.experiment.data import load_preprocessed_data

# Use single-column width for square ROC plot
IEEE_COLUMN_WIDTH = 3.5

# Suffix gridsearch.py gives the clinical+radiomics artifacts.
FEATURE_SET = "cli+rad"

# Models with a continuous score (curve) vs hard labels only (single point)
CURVE_MODELS = ("catboost", "random_forest", "svc", "rulefit")
POINT_MODELS = ("aleph", "pygol")

DISPLAY_NAMES = {
    "catboost": "CatBoost",
    "random_forest": "Random forest",
    "svc": "SVM",
    "rulefit": "RuleFit",
    "aleph": "Aleph",
    "pygol": "PyGol",
}

# Colour and line style vary together so the curves survive grayscale print.
CURVE_STYLES: dict[str, tuple[str, str]] = {
    "catboost": ("#0072B2", "-"),
    "random_forest": ("#009E73", "-."),
    "svc": ("#000000", ":"),
}
POINT_STYLES: dict[str, tuple[str, str]] = {
    "aleph": ("#CC79A7", "o"),
    "pygol": ("#F0E442", "s"),
}

# Define typing for a ROC curve (fpr, tpr, auc)
Curve = tuple[NDArray[np.float64], NDArray[np.float64], float]


def positive_scores(pipe: Pipeline, X_test: pd.DataFrame) -> NDArray[np.float64]:
    """Continuous score for the positive class, higher = more malignant."""
    classes = np.asarray(pipe[-1].classes_)
    if hasattr(pipe[-1], "predict_proba"):
        col = int(np.flatnonzero(classes == POSITIVE_LABEL)[0])
        return np.asarray(pipe.predict_proba(X_test), dtype=np.float64)[:, col]
    # Use decision_function for SVC, since probabilities weren't predicted, and it's equivalent
    score = np.asarray(pipe.decision_function(X_test), dtype=np.float64)
    # decision_function scores classes_[1]. Flip if that is not the positive.
    return score if classes[1] == POSITIVE_LABEL else -score


def operating_point(
    y_true: NDArray[np.object_], y_pred: NDArray[np.object_]
) -> tuple[float, float]:
    """(FPR, TPR) of hard label predictions, matching the results tables."""
    tpr = float(recall_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0))
    fpr = 1.0 - float(
        recall_score(y_true, y_pred, pos_label=NEGATIVE_LABEL, zero_division=0)
    )
    return fpr, tpr


def load_cached_predictions(X_test: pd.DataFrame) -> pd.DataFrame:
    """
    The holdout label predictions cached by `results.py`.

    Aleph and PyGol predict through SWI-Prolog and are slow, so their labels
    are never recomputed here.
    """
    cache_path = SAVED_RESULTS_PATH / "predictions.csv"
    if not cache_path.is_file():
        raise FileNotFoundError(f"{cache_path} not found. Run `results.py` first.")
    cache = pd.read_csv(cache_path, index_col=0)
    if not cache.index.equals(X_test.index):
        raise ValueError(
            f"{cache_path} index does not match the test set. Run `results.py` first."
        )
    return cache


def plot_roc(
    curves: dict[str, Curve], points: dict[str, tuple[float, float]], save_path: Path
) -> None:
    """
    ROC curves plus single operating points for the hard-label models.

    No title. Caotion and title in the report.
    """
    with plt.rc_context(IEEE_STYLE):
        fig, ax = plt.subplots(figsize=(IEEE_COLUMN_WIDTH, IEEE_COLUMN_WIDTH))
        ax.set_aspect("equal")

        # Chance diagonal, kept out of the legend.
        ax.plot([0, 1], [0, 1], color="0.6", linewidth=0.6, linestyle=(0, (2, 2)))

        for model, (fpr, tpr, auc) in curves.items():
            color, linestyle = CURVE_STYLES[model]
            ax.plot(
                fpr,
                tpr,
                label=f"{DISPLAY_NAMES[model]} (AUC = {auc:.2f})",
                linewidth=1.1,
                color=color,
                linestyle=linestyle,
            )
        for model, (point_fpr, point_tpr) in points.items():
            color, marker = POINT_STYLES[model]
            ax.scatter(
                point_fpr,
                point_tpr,
                label=DISPLAY_NAMES[model],
                s=28,
                color=color,
                marker=marker,
                edgecolor="black",
                linewidth=0.5,
                zorder=5,
            )

        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.grid(color="0.9", linewidth=0.5)
        ax.set_axisbelow(True)
        # Long enough handles that the dash patterns are recognisable.
        ax.legend(
            loc="lower right",
            frameon=False,
            handlelength=2.2,
            fontsize=FONT_SIZE - 1,
        )

        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    # Load-in data
    data = load_preprocessed_data()
    X_test = cast(pd.DataFrame, data["X_test"])
    y_test = cast(pd.Series, data["y_test"])
    y_true = (y_test == POSITIVE_LABEL).to_numpy()

    # Map each model that predicts probabilities to its ROC curve coords
    curves: dict[str, Curve] = {}
    for model in CURVE_MODELS:
        path = SAVED_MODELS_PATH / f"fitted_{model}_cli_rad.joblib"
        gs_model: GridSearchCV = joblib.load(path)
        pipe: Pipeline = cast(Pipeline, gs_model.best_estimator_)
        scores = positive_scores(pipe, X_test)
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc = float(roc_auc_score(y_true, scores))
        curves[model] = (
            np.asarray(fpr, dtype=np.float64),
            np.asarray(tpr, dtype=np.float64),
            auc,
        )
        print(f"{model}: AUC = {auc:.4f}")

    # Plot points for ILP models
    # Load cached aleph and pygol preds
    cache = load_cached_predictions(X_test)
    points: dict[str, tuple[float, float]] = {}
    for model in POINT_MODELS:
        key = f"{model}|cli+rad"
        if key not in cache.columns:
            raise KeyError(f"No cached predictions for {key}. Run `results.py` first.")
        points[model] = operating_point(y_test.to_numpy(), cache[key].to_numpy())
        print(f"{model}: FPR = {points[model][0]:.4f}, TPR = {points[model][1]:.4f}")

    SAVED_RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    save_path = SAVED_RESULTS_PATH / "roc_cli_rad.pdf"
    plot_roc(curves, points, save_path)
    print(f"saved {save_path}")


if __name__ == "__main__":
    main()
