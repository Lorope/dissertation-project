from argparse import ArgumentParser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from dissertation_project.experiment.analysis.rules_analysis import (
    FONT_SIZE,
    IEEE_STYLE,
)
from dissertation_project.experiment.constants import (
    CBIS_DDSM_R_CSV_PATH,
    DEFAULT_EXCLUDE_LESION_TYPE,
    MIN_ROI_RETENTION,
    ROI_RETENTION_AUDIT_PATH,
    SAVED_RESULTS_PATH,
)
from dissertation_project.experiment.data import official_split_membership

# The concatenated case-description metadata, before radiomics extraction. This
# is the only stage whose count cannot be read off the final dataset CSV.
RAW_METADATA_PATH = (
    CBIS_DDSM_R_CSV_PATH.parents[2] / ".CBIS-DDSM/csv/cbis_ddsm_metadata.csv"
)

KEEP_COLOUR = "#2a78d6"
DROP_COLOUR = "#eb6834"
TEXT_COLOUR = "#111111"


@dataclass
class Stage:
    """One node of the cascade: how many lesion views survive, and what was dropped."""

    title: str
    views: int
    # Why rows were dropped between the previous stage and this one.
    drop_label: str = ""
    n_dropped: int = 0
    # An extra italic line inside the box; only the split boxes use one.
    extra: str = ""
    children: list[Stage] = field(default_factory=list)


def class_balance(data: pd.DataFrame) -> str:
    """ "n benign / n malignant", with benign-without-callback counted as benign."""
    pathology = data["pathology"].replace("BENIGN_WITHOUT_CALLBACK", "BENIGN")
    counts = pathology.value_counts()
    return (
        f"{counts.get('BENIGN', 0):,} benign / {counts.get('MALIGNANT', 0):,} malignant"
    )


def build_cascade(
    exclude_lesion_types: str = DEFAULT_EXCLUDE_LESION_TYPE,
) -> list[Stage]:
    """The list of stages, from the raw case descriptions to train/test."""
    if not RAW_METADATA_PATH.is_file():
        raise SystemExit(
            f"No concatenated case-description metadata at {RAW_METADATA_PATH}. "
            "Run the cbis-ddsm-r metadata processor first."
        )
    if not ROI_RETENTION_AUDIT_PATH.is_file():
        raise SystemExit(
            f"No ROI audit at {ROI_RETENTION_AUDIT_PATH}. Run `roi_audit`."
        )

    raw = pd.read_csv(RAW_METADATA_PATH)
    dataset = pd.read_csv(CBIS_DDSM_R_CSV_PATH, index_col="Unnamed: 0")
    audit = pd.read_csv(ROI_RETENTION_AUDIT_PATH, index_col="row_id")

    if not dataset.index.difference(audit.index).empty:
        raise SystemExit("ROI retention audit is stale. Rerun `roi_audit`.")

    # Rows that never made it out of PyRadiomics. Overwhelmingly lesions whose
    # ROI series holds no mask matching the mammogram's dimensions.
    n_no_radiomics = len(raw) - len(dataset)

    audit = audit.loc[dataset.index]
    intact = (audit["mask_status"] == "ok") & (
        audit["retained_fraction"] >= MIN_ROI_RETENTION
    )
    complete_roi = dataset[intact.to_numpy()]

    # The lesion-type filter: one arm is modelled, the other is set aside.
    is_calc = complete_roi["abnormality_type"] == "calcification"
    drop_calc = exclude_lesion_types == "calc"
    keep = complete_roi[~is_calc] if drop_calc else complete_roi[is_calc]
    kept_name, dropped_name = (
        ("mass", "calcification") if drop_calc else ("calcification", "mass")
    )

    stages = [
        Stage(title="CBIS-DDSM case descriptions", views=len(raw)),
        Stage(
            title="Radiomics extracted",
            views=len(dataset),
            drop_label="no radiomics extracted",
            n_dropped=n_no_radiomics,
        ),
        Stage(
            title="ROI intact after preprocessing",
            views=len(complete_roi),
            drop_label="ROI overlaps zeroed pixels",
            n_dropped=len(dataset) - len(complete_roi),
        ),
        Stage(
            title=f"{kept_name.capitalize()} lesions: model input",
            views=len(keep),
            drop_label=f"{dropped_name} lesions",
            n_dropped=len(complete_roi) - len(keep),
        ),
    ]

    # The official CBIS-DDSM partition, read off the image path prefix.
    membership = official_split_membership(keep["image_file_path"])
    for side in ("train", "test"):
        part = keep[membership == side]
        stages[-1].children.append(
            Stage(
                title=f"{side.capitalize()} (official split)",
                views=len(part),
                extra=class_balance(part),
            )
        )
    return stages


def cascade_table(stages: list[Stage]) -> pd.DataFrame:
    """The cascade as a tidy frame, one row per box in the figure."""
    nodes = [node for stage in stages for node in [stage, *stage.children]]
    return pd.DataFrame(
        [
            {
                "stage": node.title,
                "views": node.views,
                "excluded_views": node.n_dropped or pd.NA,
                "exclusion_reason": node.drop_label or pd.NA,
                "class_balance": node.extra or pd.NA,
            }
            for node in nodes
        ]
    )


# The figure is laid out in units of 1/100th of its width, so that a line of
# text keeps the same physical height whatever the cascade ends up costing.
FIG_WIDTH = 4.9
UNITS_PER_INCH = 100.0 / FIG_WIDTH


def _pt(points: float) -> float:
    """Points to layout units."""
    return points / 72.0 * UNITS_PER_INCH


# Vertical space one line of each kind occupies, and the style it is drawn in.
LINES: dict[str, tuple[float, dict[str, Any]]] = {
    "title": (
        _pt(FONT_SIZE + 3.0),
        {"fontsize": FONT_SIZE - 1, "fontweight": "bold", "color": TEXT_COLOUR},
    ),
    "count": (_pt(FONT_SIZE + 2.0), {"fontsize": FONT_SIZE - 1, "color": TEXT_COLOUR}),
    "extra": (
        _pt(FONT_SIZE + 0.5),
        {"fontsize": FONT_SIZE - 2, "style": "italic", "color": "#555555"},
    ),
}
BOX_PAD = _pt(3.0)


def _box_lines(stage: Stage) -> list[tuple[str, str]]:
    """Title, the lesion-view count, and the class balance if the stage has one."""
    lines = [(stage.title, "title"), (f"{stage.views:,} lesion views", "count")]
    if stage.extra:
        lines.append((stage.extra, "extra"))
    return lines


def _drop_lines(stage: Stage) -> list[tuple[str, str]]:
    """The exclusion box for what was dropped on the way into `stage`."""
    return [
        (f"{stage.n_dropped:,} views excluded", "title"),
        (stage.drop_label, "count"),
    ]


def _height(lines: list[tuple[str, str]]) -> float:
    """Height of a box holding these (text, kind) lines."""
    return 2 * BOX_PAD + sum(LINES[kind][0] for _, kind in lines)


def _draw_box(
    ax: Axes,
    x: float,
    top: float,
    width: float,
    lines: list[tuple[str, str]],
    colour: str,
    face: str = "white",
) -> float:
    """Draw one box with its text. `top` is a positive depth; returns the height."""
    height = _height(lines)
    ax.add_patch(
        FancyBboxPatch(
            (x, -(top + height)),
            width,
            height,
            boxstyle="round,pad=0,rounding_size=1.0",
            linewidth=0.8,
            edgecolor=colour,
            facecolor=face,
            zorder=2,
        )
    )
    y = top + BOX_PAD
    for text, kind in lines:
        line_height, style = LINES[kind]
        y += line_height
        ax.text(
            x + width / 2,
            -(y - line_height / 2),
            text,
            ha="center",
            va="center",
            zorder=3,
            **style,
        )
    return height


def _arrow(
    ax: Axes, start: tuple[float, float], end: tuple[float, float], colour: str
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=6,
            linewidth=0.7,
            color=colour,
            shrinkA=0,
            shrinkB=0,
            zorder=1,
        )
    )


def plot_flow(stages: list[Stage], save_path: Path) -> None:
    """Draw the cascade: what is retained down the left, what is dropped on the right."""
    main_x, main_w = 1.0, 56.0
    drop_x, drop_w = 64.0, 35.0
    main_mid = main_x + main_w / 2
    min_gap = _pt(20.0)

    with plt.rc_context(IEEE_STYLE):
        fig = plt.figure(figsize=(FIG_WIDTH, FIG_WIDTH))
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
        ax.set_xlim(0, 100)
        ax.axis("off")

        depth = 0.0
        for index, stage in enumerate(stages):
            depth += _draw_box(
                ax, main_x, depth, main_w, _box_lines(stage), KEEP_COLOUR
            )
            if index + 1 == len(stages):
                break

            # The gap has to clear the exclusion box that hangs off it.
            drop_lines = _drop_lines(stages[index + 1])
            gap = max(min_gap, _height(drop_lines) + _pt(12.0))
            _arrow(ax, (main_mid, -depth), (main_mid, -(depth + gap)), "#666666")

            drop_top = depth + (gap - _height(drop_lines)) / 2
            _draw_box(
                ax, drop_x, drop_top, drop_w, drop_lines, DROP_COLOUR, face="#fdf2ec"
            )
            _arrow(
                ax,
                (main_mid, -(depth + gap / 2)),
                (drop_x, -(depth + gap / 2)),
                DROP_COLOUR,
            )
            depth += gap

        # The official split: two boxes side by side under the final stage.
        fork, top = depth + min_gap / 2, depth + min_gap
        child_w = (main_w - 3.0) / 2
        _arrow(ax, (main_mid, -depth), (main_mid, -fork), "#666666")
        for index, child in enumerate(stages[-1].children):
            cx = main_x + index * (child_w + 3.0) + child_w / 2
            height = _draw_box(
                ax, cx - child_w / 2, top, child_w, _box_lines(child), KEEP_COLOUR
            )
            ax.plot([main_mid, cx], [-fork, -fork], color="#666666", lw=0.7, zorder=1)
            _arrow(ax, (cx, -fork), (cx, -top), "#666666")
            depth = top + height

        # Square units: the height follows from how deep the cascade turned out.
        ax.set_ylim(-(depth + 1), 1)
        fig.set_size_inches(FIG_WIDTH, (depth + 2) / UNITS_PER_INCH)
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    logger.info(f"Flow figure written to {save_path}")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exclude",
        type=str,
        default=DEFAULT_EXCLUDE_LESION_TYPE,
        choices=["calc", "mass"],
        help="Which lesion type is excluded from the modelled arm.",
    )
    args = parser.parse_args()

    stages = build_cascade(exclude_lesion_types=args.exclude)
    SAVED_RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    # Name the outputs after the arm that is modelled, not the one excluded.
    arm = "mass" if args.exclude == "calc" else "calc"

    table = cascade_table(stages)
    csv_path = SAVED_RESULTS_PATH / f"data_flow_{arm}.csv"
    table.to_csv(csv_path, index=False)
    logger.info(f"Cascade table written to {csv_path}")
    print(table.to_string(index=False))

    plot_flow(stages, SAVED_RESULTS_PATH / f"data_flow_{arm}.pdf")


if __name__ == "__main__":
    main()
