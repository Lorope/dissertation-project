"""
Show how heavily the radiomics block is correlated with itself.
"""

from argparse import ArgumentParser
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from dissertation_project.experiment.analysis.rules_analysis import (
    FONT_SIZE,
    IEEE_STYLE,
)
from dissertation_project.experiment.constants import SAVED_RESULTS_PATH
from dissertation_project.experiment.data import load_preprocessed_data

# |r| is a magnitude, so the ramp is a single hue, light to dark.
HEAT_CMAP = LinearSegmentedColormap.from_list(
    "radiomics_blue", ["#f5f8fd", "#cfe0f5", "#2a78d6", "#12365f"]
)
SEPARATOR_COLOUR = "#444444"

# PyRadiomics feature families, in the order they are conventionally reported:
# geometry, then intensity, then the texture matrices.
FAMILY_LABELS = {
    "shape2D": "shape",
    "firstorder": "first order",
    "glcm": "GLCM",
    "gldm": "GLDM",
    "glrlm": "GLRLM",
    "glszm": "GLSZM",
    "ngtdm": "NGTDM",
}

# IEEE single-column measure in inches; the matrix is square, so the figure is
# a little taller than wide once the colourbar and axis labels are added.
IEEE_COLUMN_WIDTH = 3.5
FIG_HEIGHT = 3.3
# Most correlated pairs listed on stdout.
N_TOP_PAIRS = 10


def short(name: str) -> str:
    """Drop the PyRadiomics image-type prefix for display."""
    return name.removeprefix("original_")


def family(name: str) -> str:
    """The PyRadiomics family of a feature, e.g. original_glcm_Contrast -> glcm."""
    return short(name).split("_", 1)[0]


def abs_spearman(X: pd.DataFrame) -> pd.DataFrame:
    """|Spearman r| between every pair of columns, as HighCorrelationFilter sees it."""
    corr: pd.DataFrame = X.corr(method="spearman").abs()
    return corr


def cluster_order(corr: pd.DataFrame) -> list[str]:
    """
    Feature order from average-linkage clustering of the 1 - |r| distance.

    Purely cosmetic: it groups redundant features so the block structure is
    visible instead of being scattered by alphabetical column order.
    """
    if len(corr) < 3:
        return [str(c) for c in corr.columns]
    distance = 1.0 - corr.to_numpy()
    # Kill the floating-point asymmetry/diagonal noise squareform rejects.
    distance = (distance + distance.T) / 2.0
    np.fill_diagonal(distance, 0.0)
    order = leaves_list(linkage(squareform(distance, checks=False), method="average"))
    return [str(corr.columns[int(i)]) for i in order]


def family_order(corr: pd.DataFrame) -> tuple[list[str], dict[str, slice]]:
    """
    Features grouped by family, clustered within each family.

    Returns the ordering and, per family, the slice of the ordering it spans,
    which is what the axis labels and the separators are drawn from. Families
    not in FAMILY_LABELS (there are none in the current dataset) are kept at the
    end under their own name rather than being dropped.
    """
    families = list(FAMILY_LABELS)
    families += sorted({family(c) for c in corr.columns} - set(families))

    order: list[str] = []
    spans: dict[str, slice] = {}
    for name in families:
        members = [str(c) for c in corr.columns if family(str(c)) == name]
        if not members:
            continue
        spans[name] = slice(len(order), len(order) + len(members))
        order += cluster_order(corr.loc[members, members])
    return order, spans


def upper_triangle(corr: pd.DataFrame) -> pd.Series:
    """The unique off-diagonal pairs, indexed by the two feature names."""
    values = corr.to_numpy()
    rows, cols = np.triu_indices(values.shape[0], k=1)
    names = corr.columns
    index = pd.MultiIndex.from_arrays([names[rows], names[cols]])
    return pd.Series(values[rows, cols], index=index, name="abs_spearman")


def plot_heatmap(ax: Axes, corr: pd.DataFrame, spans: dict[str, slice]) -> None:
    """The |r| matrix, split into families."""
    image = ax.imshow(
        corr.to_numpy(), cmap=HEAT_CMAP, vmin=0.0, vmax=1.0, interpolation="none"
    )
    # Family boundaries, and a tick at the centre of each family's block.
    for span in list(spans.values())[1:]:
        for line in (ax.axhline, ax.axvline):
            line(span.start - 0.5, color=SEPARATOR_COLOUR, linewidth=0.5)
    centres = [(span.start + span.stop - 1) / 2 for span in spans.values()]
    labels = [FAMILY_LABELS.get(name, name) for name in spans]

    ax.set_xticks(centres, labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(centres, labels)
    ax.tick_params(length=0, labelsize=FONT_SIZE - 2)
    # The family ticks label both axes, so an axis title would only repeat them;
    # the feature count belongs in the caption.

    bar = ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    bar.set_label(r"$|r_s|$", fontsize=FONT_SIZE)
    bar.ax.tick_params(labelsize=FONT_SIZE - 2)


def make_figure(corr: pd.DataFrame) -> Figure:
    order, spans = family_order(corr)
    fig, ax = plt.subplots(
        figsize=(IEEE_COLUMN_WIDTH, FIG_HEIGHT), layout="constrained"
    )
    plot_heatmap(ax, corr.loc[order, order], spans)
    return fig


def report(corr: pd.DataFrame) -> None:
    """The counts behind the figure, for the caption and the write-up."""
    pairs = upper_triangle(corr)
    max_per_feature = corr.mask(np.eye(len(corr), dtype=bool)).max()
    n_features = len(max_per_feature)

    print(
        f"{len(pairs)} unique pairs of {n_features} radiomics features; "
        f"median |r_s| = {pairs.median():.2f}\n"
        f"{int((max_per_feature >= 0.99).sum())} features have a partner >= 0.99\n"
        f"Most correlated pairs:"
    )
    top = pairs.nlargest(N_TOP_PAIRS)
    for pair, value in zip(top.index, top.to_numpy()):
        a, b = cast(tuple[str, str], pair)
        print(f"  {value:.4f}  {short(a)} / {short(b)}")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    data = load_preprocessed_data()
    X_train = cast(pd.DataFrame, data["X_train"])
    radiomics_cols = cast(list[str], data["radiomics_cols"])
    corr = abs_spearman(X_train[radiomics_cols])

    report(corr)

    with plt.rc_context(IEEE_STYLE):
        fig = make_figure(corr)

    SAVED_RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    out = args.out or SAVED_RESULTS_PATH / "radiomics_correlation.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
