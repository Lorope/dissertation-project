"""
Do analysis of rules for aleph and pygol.

Two options: the per-rule coverage figure for one fitted model, and `--table`,
the theory size and complexity table across both ILP models.
"""

import re
from argparse import ArgumentParser
from pathlib import Path
from typing import Any, cast

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from dissertation_project.experiment.analysis.results import FEATURE_SETS, write_table
from dissertation_project.experiment.constants import (
    SAVED_MODELS_PATH,
    SAVED_RESULTS_PATH,
)
from dissertation_project.experiment.data import load_preprocessed_data

# Colours for true and false positives in rules bar chart
POS_COLOUR = "#2a78d6"
NEG_COLOUR = "#eb6834"

# A body literal, e.g. "original_glcm_Contrast(A,level5)".
LITERAL = re.compile(r"(\w+)\(\w+,\s*([^)]+)\)")

# IEEE double-column width in inches (181.6 mm). The rule text is far too wide
# for the 3.5 in single-column measure.
IEEE_WIDTH = 7.16
FONT_SIZE = 9
# Gap between the top of the axes and the legend, in inches.
LEGEND_GAP = 0.06
DISPLAY_NAMES = {
    "catboost": "CatBoost",
    "random_forest": "Random forest",
    "svc": "SVM",
    "rulefit": "RuleFit",
    "aleph": "Aleph",
    "pygol": "PyGol",
}

# Models whose theory the complexity table describes
RULE_MODELS = ("aleph", "pygol")

# Rules plotted by default. PyGol induces theories far too large to draw whole.
DEFAULT_TOP_N = 5

IEEE_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE - 1,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE,
    "axes.linewidth": 0.6,
    # Use STIX for the "^" conjunction (not found in TNR)
    "mathtext.fontset": "stix",
    # IEEE rejects Type 3 fonts; 42 embeds TrueType instead.
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def format_clause(clause: str, number: int) -> str:
    """
    Format a Prolog clause as one readable condition per line.
    E.g.
        R2  mass_margins = ill_defined
            ^ firstorder_InterquartileRange = level4
    """
    body = clause.split(":-", 1)[-1]
    conditions = [
        f"{feature.removeprefix('original_')} = {value}"
        for feature, value in LITERAL.findall(body)
    ]
    prefix = f"R{number}"
    if not conditions:
        return f"{prefix}  (empty body)"
    indent = " " * (len(prefix) + 2)
    first, *rest = conditions
    return "\n".join(
        [f"{prefix}  {first}"] + [rf"{indent}$\wedge$ {cond}" for cond in rest]
    )


def plot_rule_coverage(
    summary: pd.DataFrame, save_path: Path, note: str | None = None
) -> None:
    """
    One horizontal bar per rule, split into the positives and negatives it covers.

    Bars are drawn in the order the rows are given, and labelled with the `rule`
    column, so a caller that passes a subset keeps the theory's own numbering.

    Args:
        note: Drawn above the axes, opposite the legend. Say here how many rules
            of the theory are plotted for clarity.
    """
    labels = [
        format_clause(clause, number)
        for number, clause in zip(summary["rule"], summary["clause"])
    ]
    positions = list(range(len(summary)))
    # Tall enough that a multi-condition label does not run into its neighbours.
    n_lines = sum(label.count("\n") + 1 for label in labels)

    with plt.rc_context(IEEE_STYLE):
        fig, ax = plt.subplots(figsize=(IEEE_WIDTH, 0.30 * n_lines + 1.3))
        ax.barh(
            positions,
            summary["pos_covered"],
            color=POS_COLOUR,
            label="Positive",
            height=0.55,
            edgecolor="white",
            linewidth=0.8,
        )
        ax.barh(
            positions,
            summary["neg_covered"],
            left=summary["pos_covered"],
            color=NEG_COLOUR,
            label="Negative",
            height=0.55,
            edgecolor="white",
            linewidth=0.8,
        )

        widest = summary["covered"].max()
        for y, covered, precision in zip(
            positions, summary["covered"], summary["precision"]
        ):
            ax.text(covered + widest * 0.015, y, f"{precision:.2f}", va="center")
        # Room for those labels, which sit past the end of the longest bar
        ax.set_xlim(0, widest * 1.12)

        ax.set_yticks(positions)
        ax.set_yticklabels(labels, ha="left")
        # Reversed limits put the first row at the top
        ax.set_ylim(len(summary) - 0.5, -0.5)
        ax.set_xlabel("Examples covered (number at bar end: precision)")
        legend = ax.legend(frameon=False, ncol=2, loc="lower right")
        ax.grid(axis="x", color="0.9", linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)

        # Push the rule text clear of the bars
        fig.canvas.draw()
        label_width = max(
            text.get_window_extent().width for text in ax.get_yticklabels()
        )
        ax.tick_params(axis="y", length=0, pad=label_width * 72 / fig.dpi + 4)

        # Add the legend a fixed distance above the axes
        axes_height = ax.get_window_extent().height / fig.dpi
        legend.set_bbox_to_anchor((1, 1 + LEGEND_GAP / axes_height), ax.transAxes)

        # The note is at the same height as legend on the opposite side
        if note:
            ax.annotate(
                note,
                xy=(0, 1),
                xycoords="axes fraction",
                xytext=(0, LEGEND_GAP * 72),
                textcoords="offset points",
                va="bottom",
                ha="left",
                style="italic",
            )

        fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def ilp_theory(clf: Any, X: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    """Clause hits and body-literal counts for Aleph or PyGol."""
    literals = [
        len(LITERAL.findall(clause.split(":-", 1)[-1])) for clause in clf.get_theory()
    ]
    return clf.rule_hits(X), literals


def complexity_table(feature_set: str, split: str) -> pd.DataFrame:
    """Theory size and complexity, one row per model in `RULE_MODELS`."""
    data_dict = load_preprocessed_data()
    X_eval = cast(pd.DataFrame, data_dict[f"X_{split}"])

    rows = []
    for model in RULE_MODELS:
        path = SAVED_MODELS_PATH / f"fitted_{model}{FEATURE_SETS[feature_set]}.joblib"
        if not path.is_file():
            continue
        gs: GridSearchCV = joblib.load(path)
        pipe: Pipeline = gs.best_estimator_
        clf = pipe[-1]
        # Rules refer to the transformed features, so coverage is asked of those.
        X = pipe[:-1].transform(X_eval)

        print(f"scoring {model} ...")
        hits, literals = ilp_theory(clf, X)
        covered = hits.sum(axis=0)
        rows.append(
            {
                "model": DISPLAY_NAMES[model],
                "clauses": len(literals),
                "mean_literals": pd.Series(literals).mean(),
                "max_literals": pd.Series(literals).max(),
                "mean_covered": covered.mean(),
                "covered_share": float(hits.any(axis=1).mean()) if literals else 0.0,
            }
        )

    if not rows:
        raise FileNotFoundError(
            f"No fitted rule-model artifacts for '{feature_set}' in "
            f"{SAVED_MODELS_PATH}. Run the grid searches first."
        )
    return pd.DataFrame(rows).set_index("model")


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "model_save_name",
        type=str,
        nargs="?",
        help="Model save name (without '.joblib' suffix). Not needed with --table.",
    )
    parser.add_argument(
        "--table",
        action="store_true",
        default=False,
        help=(
            "Write the theory size and complexity table over both ILP "
            "models, instead of one model's coverage figure."
        ),
    )
    parser.add_argument(
        "--features",
        choices=tuple(FEATURE_SETS),
        default="cli+rad",
        help="With --table, the feature set whose fitted models are read.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        default=False,
        help="Report coverage over the training set instead of the holdout.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=DEFAULT_TOP_N,
        help=(
            "Plot only this many rules, the ones covering the most examples. "
            "The printed table always covers the whole theory. Pass a number "
            "at least as large as the theory to plot every rule."
        ),
    )
    args = parser.parse_args()
    split = "train" if args.train else "test"

    if args.table:
        table = complexity_table(args.features, split)
        print(f"\n== Theory complexity ({args.features}, {split}) ==")
        print(table.round(3).to_string())
        SAVED_RESULTS_PATH.mkdir(parents=True, exist_ok=True)
        write_table(table, f"theory_complexity{FEATURE_SETS[args.features]}_{split}")
        print(f"\nTable written to {SAVED_RESULTS_PATH}.")
        return

    if not args.model_save_name:
        parser.error("give a model save name, or --table")

    gs = joblib.load(
        (SAVED_MODELS_PATH / str(args.model_save_name)).with_suffix(".joblib")
    )
    pipe = gs.best_estimator_
    clf = pipe[-1]

    data_dict = load_preprocessed_data()
    X, y = data_dict[f"X_{split}"], data_dict[f"y_{split}"]

    # The classifier sees the transformed frame, so coverage is asked of that
    # rather than of the raw features.
    summary = clf.rule_coverage(pipe[:-1].transform(X), y)

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summary.drop(columns="clause"))
        print()
    for rule, clause in zip(summary["rule"], summary["clause"]):
        print(f"{rule}. {clause}")

    print()
    print(f"examples          {summary.attrs['n_examples']}")
    print(f"positives         {summary.attrs['n_pos']}")
    print(f"covered by theory {summary.attrs['theory_covered']}")
    print(f"  of which pos    {summary.attrs['theory_pos_covered']}")

    # An empty theory has no bars to draw.
    if summary.empty:
        print("\nNo rules induced, so no coverage figure.")
        return

    # Highest coverage first, which is also the order the bars are drawn in.
    shown = summary.nlargest(args.top, "covered")

    # Cropped rules doean't thow the entire picture. Flag here.
    if len(shown) < len(summary):
        note = f"{len(shown)} highest-coverage of {len(summary)} rules"
    else:
        note = f"All {len(shown)} rules"
    print(f"\n{note}.")

    SAVED_RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    # PDF (vector), so it stays sharp at whatever size the document sets it
    save_path = SAVED_RESULTS_PATH / f"rule_coverage_{args.model_save_name}_{split}.pdf"
    plot_rule_coverage(shown, save_path, note=note)
    print(f"\nFigure written to {save_path}.")


# The ILP classifiers spawn worker processes, which re-import this module.
if __name__ == "__main__":
    main()
