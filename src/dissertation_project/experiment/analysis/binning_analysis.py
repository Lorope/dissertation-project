"""
Visualise what optbinning did to one feature in a fitted pipeline.

Loads a fitted searcher, pulls the DynamicBinningProcess out of its best
pipeline, and plots the feature's training distribution (split by class, since
optbinning picks cutoffs supervised by the target) with the learned cutoffs
overlaid, plus the per-bin malignancy rate. The bins are labelled level1..levelN
to match the categorical values the binner emits (and hence the learned rules).

Also prints optbinning's own binning table (counts, event rates, WoE, IV).
"""

from argparse import ArgumentParser
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from dissertation_project.experiment.analysis.rules_analysis import (
    FONT_SIZE,
    IEEE_STYLE,
    IEEE_WIDTH,
)
from dissertation_project.experiment.constants import (
    SAVED_BINNING_PATH,
    SAVED_MODELS_PATH,
)
from dissertation_project.experiment.data import load_preprocessed_data
from dissertation_project.transforms import DynamicBinningProcess

BENIGN_COLOUR = "#2a78d6"
MALIGNANT_COLOUR = "#eb6834"
CUTOFF_COLOUR = "#444444"
N_HIST_BINS = 50


def load_binner(model: str, feature_set: str) -> tuple[DynamicBinningProcess, Any]:
    """The fitted binner of a saved searcher's best pipeline, and that pipeline."""
    path = SAVED_MODELS_PATH / f"fitted_{model}_{feature_set}.joblib"
    if not path.is_file():
        raise SystemExit(f"No fitted model at {path}. Run the grid search first.")
    searcher = joblib.load(path)
    pipe = searcher.best_estimator_
    binner = pipe.named_steps.get("binner")
    if not isinstance(binner, DynamicBinningProcess):
        raise SystemExit(
            f"The best {model}/{feature_set} pipeline has no optbinning step "
            f"(binner is {type(binner).__name__})."
        )
    return binner, pipe


def continuous_input(pipe: Any, X: pd.DataFrame) -> pd.DataFrame:
    """X transformed through the steps before the binner (what the binner saw)."""
    binner_idx = [name for name, _ in pipe.steps].index("binner")
    if binner_idx == 0:
        return X
    transformed: pd.DataFrame = pipe[:binner_idx].transform(X)
    return transformed


def binning_stats(
    binner: DynamicBinningProcess, feature: str
) -> tuple[np.ndarray, pd.DataFrame]:
    """Numeric split points and optbinning's per-bin table for one feature."""
    if feature not in binner.numerical_variables_:
        # Print available features
        available = "\n  ".join(binner.numerical_variables_)
        raise SystemExit(
            f"'{feature}' was not binned in this pipeline (dropped by feature "
            f"selection, or a clinical/categorical column).\n"
            f"Binned features:\n  {available}"
        )
    optb = binner.get_binned_variable(feature)
    return np.asarray(optb.splits, dtype=float), optb.binning_table.build()


def plot_binning(
    values: pd.Series,
    malignant: pd.Series,
    splits: np.ndarray,
    table: pd.DataFrame,
    feature: str,
    log_x: bool,
) -> Figure:
    """
    Two stacked graphs:
        1. Top: class-split histogram with cutoff lines
        2. Bottom: equal-width bar per level with malignant rate

    The bottom axis is categorical and DOESN'T share the x-axis with top.
    This makes it more legible.
    """
    finite = values.dropna()
    nonzero = finite[finite != 0]
    scale: dict[str, Any] = {}
    if not log_x or nonzero.empty:
        edges = np.histogram_bin_edges(finite, bins=N_HIST_BINS)
    # Plot using asinh if there are negative values
    elif (finite <= 0).any():
        linear_width = float(np.percentile(nonzero.abs(), 5))
        lo, hi = np.arcsinh(np.array([finite.min(), finite.max()]) / linear_width)
        edges = np.sinh(np.linspace(lo, hi, N_HIST_BINS + 1)) * linear_width
        scale = {"value": "asinh", "linear_width": linear_width}
    else:
        edges = np.geomspace(finite.min(), finite.max(), N_HIST_BINS + 1)
        scale = {"value": "log"}

    fig, (ax_hist, ax_rate) = plt.subplots(
        2,
        1,
        figsize=(IEEE_WIDTH, 3.6),
        height_ratios=[1.6, 1],
        layout="constrained",
    )

    ax_hist.hist(
        finite[~malignant],
        bins=edges,
        color=BENIGN_COLOUR,
        alpha=0.6,
        label="benign",
    )
    ax_hist.hist(
        finite[malignant],
        bins=edges,
        color=MALIGNANT_COLOUR,
        alpha=0.6,
        label="malignant",
    )
    for split in splits:
        ax_hist.axvline(split, color=CUTOFF_COLOUR, linestyle="--", linewidth=0.9)
    axis_label = feature.removeprefix("original_")
    if scale:
        name = scale.pop("value")
        ax_hist.set_xscale(name, **scale)
        # The bottom axis stays linear-in-level, so say which one is warped.
        axis_label += (
            " (log x axis)"
            if name == "log"
            else f" (asinh x axis, linear within \u00b1{scale['linear_width']:.3g})"
        )
    ax_hist.set_ylabel("views")
    ax_hist.set_xlabel(axis_label)
    # Above the axes, outside the plotting area, so it never covers the data.
    ax_hist.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, borderaxespad=0)

    n_bins = len(splits) + 1
    rates = table["Event rate"].iloc[:n_bins].to_numpy(dtype=float)
    counts = table["Count"].iloc[:n_bins].to_numpy(dtype=int)
    intervals = table["Bin"].iloc[:n_bins]
    prevalence = float(malignant.mean())

    positions = np.arange(n_bins)
    ax_rate.bar(
        positions,
        rates,
        width=0.75,
        color=MALIGNANT_COLOUR,
        alpha=0.5,
        edgecolor=MALIGNANT_COLOUR,
    )
    ax_rate.axhline(prevalence, color=CUTOFF_COLOUR, linestyle=":", linewidth=0.9)
    # Just outside the right spine (x in axes fraction, y in data coords),
    # so it can't collide with the bars or their count labels.
    ax_rate.text(
        1.005,
        prevalence,
        f"prevalence\n{prevalence:.2f}",
        transform=ax_rate.get_yaxis_transform(),
        va="center",
        ha="left",
        fontsize=FONT_SIZE - 2,
        color=CUTOFF_COLOUR,
    )
    for position, rate, count in zip(positions, rates, counts):
        ax_rate.annotate(
            f"n={count}",
            (position, rate),
            textcoords="offset points",
            xytext=(0, 2),
            ha="center",
            fontsize=FONT_SIZE - 2,
        )
    ax_rate.set_xticks(positions)
    ax_rate.set_xticklabels(
        [f"level{i + 1}\n{interval}" for i, interval in enumerate(intervals)]
    )
    ax_rate.set_ylim(0, 1)
    ax_rate.set_ylabel("malignant rate")

    return fig


def visualise_binning(feature: str, model: str, feature_set: str, log_x: bool) -> None:
    data = load_preprocessed_data()
    X_train: pd.DataFrame = data["X_train"]  # type: ignore[assignment]
    y_train: pd.Series = data["y_train"]  # type: ignore[assignment]

    binner, pipe = load_binner(model, feature_set)
    splits, table = binning_stats(binner, feature)
    X_cont = continuous_input(pipe, X_train)
    malignant = (y_train == "MALIGNANT").reindex(X_cont.index)

    print(f"optbinning table for {feature} ({model}, {feature_set}):")
    print(table.to_string())

    with plt.rc_context(IEEE_STYLE):
        fig = plot_binning(
            X_cont[feature], malignant, splits, table, feature, log_x=log_x
        )
        SAVED_BINNING_PATH.mkdir(parents=True, exist_ok=True)
        save_path = SAVED_BINNING_PATH / f"binning_{model}_{feature_set}_{feature}.pdf"
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    print(f"Figure written to {save_path}")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("feature", type=str, help="Feature to visualise the bins of.")
    parser.add_argument(
        "--model",
        type=str,
        default="aleph",
        help="Which fitted model's binner to use (its best pipeline).",
    )
    parser.add_argument(
        "--feature-set",
        type=str,
        default="cli_rad",
        choices=["cli_rad", "cli", "rad"],
        help="Which fitted feature-set variant of the model to use.",
    )
    parser.add_argument(
        "--log-x",
        action="store_true",
        help="Log-scale the x axis (or asinh if the feature can be negative).",
    )
    args = parser.parse_args()
    visualise_binning(args.feature, args.model, args.feature_set, args.log_x)


if __name__ == "__main__":
    main()
